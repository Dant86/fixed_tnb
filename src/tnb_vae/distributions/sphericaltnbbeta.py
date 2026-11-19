"""Spherical TNBBeta distributions with epsilon fixed at (d - 1) / 2."""

from __future__ import annotations

import math

import torch
from scipy import special
from torch import distributions, nn
from torch.distributions import constraints

from tnb_vae.core import math_ops
from tnb_vae.distributions import spherical


class _UnitVector(constraints.Constraint):
    """Checks whether the given vector is a unit vector (or batch of them)."""

    event_dim = 1

    def check(self, value: torch.Tensor) -> torch.Tensor:
        norm = math_ops.vector_norm(value, dim=-1)
        return norm.isclose(torch.ones_like(norm))


class _OpenInterval(constraints.Constraint):
    """Checks whether the given vector contains elements within an open interval."""

    def __init__(self, lower: float, upper: float) -> None:
        self._lower = lower
        self._upper = upper

    def check(self, value: torch.Tensor) -> torch.Tensor:
        return (value > self._lower) & (value < self._upper)


class SphericalKLQuadrature(nn.Module):
    """Evaluate H_a(x), a=(dim-1)/2, from log(1-x).

    Fixed nodes; all derivatives with respect to x's parameters use autograd.
    Keep buffers in float64: move with .to(device), not .float().
    Numerical quadrature order must be validated over the intended domain.
    """

    u: torch.Tensor
    s: torch.Tensor
    log_u: torch.Tensor
    log_s: torch.Tensor
    weights: torch.Tensor

    def __init__(self, dim: int, order: int = 256) -> None:
        """Initialize quadrature nodes for the given dimension and order."""
        super().__init__()
        if dim < 2 or int(dim) != dim:
            raise ValueError("dim must be an integer >= 2")
        if order < 1 or int(order) != order:
            raise ValueError("order must be a positive integer")
        self.a = (dim - 1) / 2
        z, weights = special.roots_jacobi(order, self.a - 1, -0.5)
        u = torch.tensor((1 - z) / 2, dtype=torch.float64)
        self.register_buffer("u", u)  # 1-S, computed without subtracting S
        self.register_buffer("s", torch.tensor((1 + z) / 2, dtype=torch.float64))
        self.register_buffer("log_u", u.log())
        self.register_buffer("log_s", torch.log1p(-u))
        self.register_buffer(
            "weights",
            torch.tensor(weights / weights.sum(), dtype=torch.float64),
        )

    def forward(self, log_one_minus_x: torch.Tensor) -> torch.Tensor:
        """Return H_a(x); input must be <= 0, on the buffers' device."""
        log_delta = log_one_minus_x.double()
        x = -torch.expm1(log_delta)
        # Accurate near x=0; clamp only the INACTIVE formula near x=1.
        small_x = -torch.log1p(-x.clamp(max=0.5)[..., None] * self.s)
        # Accurate near x=1: 1-x*S = (1-S) + (1-x)*S.
        large_x = -torch.logaddexp(self.log_u, log_delta[..., None] + self.log_s)
        values = torch.where((x <= 0.5)[..., None], small_x, large_x)
        return (values * self.weights).sum(-1)


class SphericalTNBBeta(spherical.SphericalPosterior):
    """A spherical distribution with free p, q, and unit mean direction."""

    has_rsample = True

    @property
    def arg_constraints(self) -> dict[str, constraints.Constraint]:
        """Return the constraints on the shape parameters and mean."""
        return {
            "_p": _OpenInterval(0, 1),
            "_q": constraints.half_open_interval(0, 1),
            "_mu": _UnitVector(),
        }

    def __init__(
        self,
        p: float | torch.Tensor,
        q: float | torch.Tensor,
        mu: torch.Tensor,
        validate_args: bool | None = None,
    ) -> None:
        """Initialize the distribution with broadcastable shape parameters.

        Args:
            p: Shape parameter strictly between zero and one.
            q: Shape parameter in the half-open interval [0, 1).
            mu: Unit mean direction with shape [..., d].
            validate_args: Whether to validate parameter constraints.
        """
        self._p = torch.as_tensor(p, device=mu.device, dtype=mu.dtype)
        self._q = torch.as_tensor(q, device=mu.device, dtype=mu.dtype)
        self._mu = mu
        d = mu.shape[-1]
        self._d = d
        epsilon = torch.as_tensor((d - 1) / 2, device=mu.device, dtype=mu.dtype)
        self._gamma_base = distributions.Gamma(epsilon, 1)
        self._normal_base = distributions.Normal(
            loc=torch.zeros(mu.shape[-1] - 1, dtype=mu.dtype, device=mu.device),
            scale=torch.ones(mu.shape[-1] - 1, dtype=mu.dtype, device=mu.device),
        )

        batch_shape = math_ops.broadcast_shapes(
            self._p.shape, self._q.shape, mu.shape[:-1]
        )

        super().__init__(
            batch_shape=batch_shape,
            event_shape=torch.Size([mu.shape[-1]]),
            validate_args=validate_args,
        )

    @property
    def mean_direction(self) -> torch.Tensor:
        """Return the unit direction about which the posterior is symmetric."""
        return self._mu

    def rsample(
        self,
        sample_shape: torch.Size | list[int] | tuple[int, ...] = (),
    ) -> torch.Tensor:
        """Draw differentiable samples.

        Args:
            sample_shape: Leading sample dimensions.

        Returns:
            Samples with shape sample_shape + batch_shape + event_shape.
        """
        sample_shape = torch.Size(sample_shape)
        draw_shape = sample_shape + self.batch_shape

        gamma_1, gamma_2 = (
            self._gamma_base.rsample(sample_shape=draw_shape),
            self._gamma_base.rsample(sample_shape=draw_shape),
        )

        logit_z = torch.log(gamma_1) - torch.log(gamma_2)
        logit_u = 2 * torch.arcsinh(torch.sqrt(1 - self._q) * torch.sinh(logit_z / 2))
        logit_y = torch.logit(self._p) + logit_u

        # The Normal base already has batch shape (d - 1,), so this
        # produces sample_shape + batch_shape + (d - 1,).
        xi = self._normal_base.rsample(sample_shape=draw_shape)
        xi = xi / math_ops.vector_norm(xi, dim=-1, keepdim=True)

        return math_ops.householder_reflection(mu=self._mu, xi=xi, ell=logit_y)

    def log_prob(self, value: torch.Tensor) -> torch.Tensor:
        """Evaluate the log density on the unit sphere.

        Args:
            value: Unit vectors with final dimension equal to event_shape.

        Returns:
            Log densities with the broadcast sample and batch dimensions.
        """
        t = (value * self._mu).sum(dim=-1)

        a = (self._d - 1) / 2
        left = self._p * (1 - t)
        right = (1 - self._p) * (1 + t)

        one_minus_bt = left + right
        t_minus_b = right - left

        D = (1 - self._q) * one_minus_bt.square() + self._q * t_minus_b.square()

        spherical_surface_area = (
            math.log(2) + self._d / 2 * math.log(math.pi) - math.lgamma(self._d / 2)
        )

        return (
            -spherical_surface_area
            + a
            * (
                torch.log1p(-self._q)
                + math.log(4.0)
                + torch.log(self._p)
                + torch.log1p(-self._p)
            )
            + torch.log(one_minus_bt)
            - (self._d / 2) * torch.log(D)
        )

    def kl_to_uniform(self) -> torch.Tensor:
        """Calculate KL divergence to the uniform distribution on the sphere."""
        quad = SphericalKLQuadrature(dim=self._d, order=256).to(self._mu.device)

        p64 = self._p.double()
        q64 = self._q.double()
        a = (self._d - 1) / 2

        log_one_minus_q = torch.log1p(-q64)
        log_four_p_product = math.log(4) + torch.log(p64) + torch.log1p(-p64)
        log_one_minus_r = log_one_minus_q + log_four_p_product

        return (
            -0.5 * log_one_minus_q
            - a * log_four_p_product
            - 0.5 * quad(log_one_minus_q)
            - a * quad(log_one_minus_r)
        )

    def _log_gamma_similarity(self, y: torch.Tensor, p: torch.Tensor) -> torch.Tensor:
        return (
            torch.log(p)
            + torch.log(1 - p)
            + torch.log(y)
            + torch.log(1 - y)
            - 2 * torch.log(p * (1 - y) + (1 - p) * y)
        )
