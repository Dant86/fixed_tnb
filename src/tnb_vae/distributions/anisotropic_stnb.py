"""Determinant-one tangent covariance for a spherical TNBBeta law."""

from __future__ import annotations

import math
from typing import cast

import torch
from torch import distributions
from torch.distributions import constraints

from tnb_vae.core import math_ops
from tnb_vae.distributions._spherical import _UnitSphere, log_surface_area
from tnb_vae.distributions.sphericaltnbbeta import _OpenInterval


class AnisotropicSphericalTNBBeta(distributions.Distribution):
    """A normalized Gaussian followed by a shift of the latitude odds.

    Pass either diagonal log precisions or a low-rank precision factor in the
    Householder tangent frame of mu. The frame is smooth within each hemisphere
    of mu[..., 0] and changes chart at zero. The base axial variance is 1 - q.
    The direction-specific q(v) may be negative. Sampling uses Gaussian noise
    for all directions and has no count mixture.

    The diagonal variant uses O(d) work per draw or score. The rank-r variant
    uses O(d r) storage, O(d r² + r³) setup and O(d r + r²) work per draw.
    Scoring after setup takes O(d r), with no dense d-by-d matrix.
    """

    has_rsample = True

    @property
    def arg_constraints(self) -> dict[str, constraints.Constraint]:
        """Return the global shape and unit direction constraints."""
        return {
            "p": _OpenInterval(0, 1),
            "q": constraints.half_open_interval(0, 1),
            "mean_direction": _UnitSphere(),
        }

    @property
    def support(self) -> constraints.Constraint:
        """Return the unit sphere constraint."""
        return _UnitSphere()

    def __init__(
        self,
        p: float | torch.Tensor,
        q: float | torch.Tensor,
        mu: torch.Tensor,
        *,
        diagonal: torch.Tensor | None = None,
        low_rank: torch.Tensor | None = None,
        validate_args: bool | None = None,
    ) -> None:
        """Initialize with broadcastable parameters.

        Args:
            p: Latitude median in (0, 1).
            q: Global squeeze in [0, 1).
            mu: Floating-point unit direction of shape [..., d], with d >= 2.
            diagonal: Tangent log precision of shape [..., d - 1]. The mean
                log precision is removed so the determinant is one.
            low_rank: Factor B of shape [..., d - 1, r], 1 <= r <= d - 1,
                for precision I + B Bᵀ before determinant normalization.
            validate_args: Whether to validate parameters and support.
        """
        if mu.ndim == 0 or mu.shape[-1] < 2 or not mu.is_floating_point():
            raise ValueError("mu must be a floating-point direction with d >= 2.")
        if (diagonal is None) == (low_rank is None):
            raise ValueError("Provide exactly one of diagonal and low_rank.")
        dim = mu.shape[-1]
        tangent_dim = dim - 1
        p = torch.as_tensor(p, device=mu.device, dtype=mu.dtype)
        q = torch.as_tensor(q, device=mu.device, dtype=mu.dtype)
        shape = diagonal if diagonal is not None else low_rank
        assert shape is not None
        shape = shape.to(mu)
        if diagonal is not None:
            if shape.shape[-1:] != (tangent_dim,):
                raise ValueError("diagonal must have shape [..., d - 1].")
            shape_batch = shape.shape[:-1]
        else:
            if (
                shape.ndim < 2
                or shape.shape[-2] != tangent_dim
                or not 1 <= shape.shape[-1] <= tangent_dim
            ):
                raise ValueError("low_rank must have shape [..., d - 1, r].")
            shape_batch = shape.shape[:-2]

        batch = math_ops.broadcast_shapes(mu.shape[:-1], p.shape, q.shape, shape_batch)
        self.mean_direction = mu.expand(batch + (dim,))
        self.p = p.expand(batch)
        self.q = q.expand(batch)
        super().__init__(batch, torch.Size((dim,)), validate_args=validate_args)
        if self._validate_args and not torch.isfinite(shape).all():
            raise ValueError("Tangent precision parameters must be finite.")

        if diagonal is not None:
            log_precision = shape - shape.mean(dim=-1, keepdim=True)
            self._half_log_precision = log_precision / 2
            self._factor = None
        else:
            self._factor = shape
            rank = shape.shape[-1]
            eye = torch.eye(rank, device=shape.device, dtype=shape.dtype)
            self._chol = torch.linalg.cholesky(eye + shape.mT @ shape)
            self._half_log_precision = (
                -self._chol.diagonal(dim1=-2, dim2=-1).log().sum(-1, keepdim=True)
                / tangent_dim
            )

    def expand(
        self,
        batch_shape: torch.Size | list[int] | tuple[int, ...],
        _instance: AnisotropicSphericalTNBBeta | None = None,
    ) -> AnisotropicSphericalTNBBeta:
        """Add broadcast batch dimensions while sharing the tangent factorization."""
        batch_shape = torch.Size(batch_shape)
        new = cast(
            AnisotropicSphericalTNBBeta,
            self._get_checked_instance(AnisotropicSphericalTNBBeta, _instance),
        )
        new.mean_direction = self.mean_direction.expand(batch_shape + self.event_shape)
        new.p = self.p.expand(batch_shape)
        new.q = self.q.expand(batch_shape)
        new._half_log_precision = self._half_log_precision
        new._factor = self._factor
        if self._factor is not None:
            new._chol = self._chol
        super(AnisotropicSphericalTNBBeta, new).__init__(
            batch_shape, self.event_shape, validate_args=False
        )
        new._validate_args = self._validate_args
        return new

    def _sample_tangent(self, draw_shape: torch.Size) -> torch.Tensor:
        tangent_dim = self.event_shape[0] - 1
        tangent = torch.randn(
            draw_shape + (tangent_dim,),
            device=self.mean_direction.device,
            dtype=self.mean_direction.dtype,
        )
        if self._factor is not None:
            rank = self._factor.shape[-1]
            auxiliary = torch.randn(
                draw_shape + (rank,), device=tangent.device, dtype=tangent.dtype
            )
            # Gaussian conditioning: remove the regression on Bᵀg + h.
            residual = self._factor.mT @ tangent.unsqueeze(-1) + auxiliary.unsqueeze(-1)
            lower = torch.linalg.solve_triangular(self._chol, residual, upper=False)
            correction = torch.linalg.solve_triangular(self._chol.mT, lower, upper=True)
            tangent = tangent - (self._factor @ correction).squeeze(-1)
        return tangent * (-self._half_log_precision).exp()

    def rsample(
        self,
        sample_shape: torch.Size | list[int] | tuple[int, ...] = (),
    ) -> torch.Tensor:
        """Draw differentiable unit vectors with the requested sample shape."""
        draw_shape = torch.Size(sample_shape) + self.batch_shape
        tangent = self._sample_tangent(draw_shape)
        radius = math_ops.vector_norm(tangent).clamp_min(
            torch.finfo(tangent.dtype).tiny
        )
        axial = torch.randn_like(radius) * (1 - self.q).sqrt()
        # If t is the normalized axial height, atanh(t) = asinh(axial / radius).
        ell = 2 * torch.asinh(axial / radius) + self.p.log() - torch.log1p(-self.p)
        return math_ops.householder_reflection(
            self.mean_direction, tangent / radius.unsqueeze(-1), ell
        )

    def log_prob(self, value: torch.Tensor) -> torch.Tensor:
        """Evaluate the normalized density with respect to sphere surface area."""
        if self._validate_args:
            self._validate_sample(value)
        mu = self.mean_direction
        dim = self.event_shape[0]
        # Half squared chord lengths evaluate 1 ± t accurately at either pole.
        north, south = value - mu, value + mu
        left = self.p * (north.square().sum(-1) / 2)
        right = (1 - self.p) * (south.square().sum(-1) / 2)
        # Both residuals have the same tangent coordinates. At either exact
        # pole, prefer the zero residual even if t-r is very small.
        near_north = (value * mu).sum(-1, keepdim=True) >= 0
        tangent = math_ops.apply_householder_frame(
            mu, torch.where(near_north, north, south)
        )[..., 1:]

        # Squares of these coordinates sum to
        # (t-r)^2 + (1-q)(1-r^2) yᵀΛ⁻¹y, with r = 2p-1.
        axial = (right - left).unsqueeze(-1)
        sigma = (1 - self.q).sqrt()
        shift_scale = 2 * self.p.sqrt() * (1 - self.p).sqrt()
        tangent = tangent * (sigma * shift_scale).unsqueeze(-1)
        tangent = tangent * self._half_log_precision.exp()
        terms = [axial, tangent]
        if self._factor is not None:
            factor = self._factor.to(tangent)
            terms.append((factor.mT @ tangent.unsqueeze(-1)).squeeze(-1))
        whitened = torch.cat(terms, dim=-1)
        scale = (
            whitened.detach()
            .abs()
            .amax(dim=-1)
            .clamp_min(torch.finfo(whitened.dtype).tiny)
        )
        log_norm = scale.log() + math_ops.vector_norm(whitened / scale[..., None]).log()
        log_shift = math.log(4) + self.p.log() + torch.log1p(-self.p)
        return (
            -log_surface_area(dim)
            + (dim - 1) / 2 * (torch.log1p(-self.q) + log_shift)
            + (right + left).log()
            - dim * log_norm
        )
