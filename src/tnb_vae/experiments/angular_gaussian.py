"""Gaussian comparators with a deterministic angular density."""

import math

import torch
from scipy.special import roots_legendre


class RadialQuadrature:
    """Gauss–Legendre rule on standardized log radius around its mode."""

    def __init__(self, order: int, like: torch.Tensor) -> None:
        """Put fixed nodes and log weights on the working dtype and device."""
        nodes, weights = roots_legendre((order + 2) // 3)
        # Resolve the peak finely and still cover the asymmetric tails in low d.
        nodes, weights = like.new_tensor(nodes), like.new_tensor(weights)
        self.nodes = torch.cat((8 * nodes - 12, 4 * nodes, 8 * nodes + 12))
        self.log_weights = torch.cat((8 * weights, 4 * weights, 8 * weights)).log()


class Gaussian:
    """Diagonal or scaled low-rank precision Gaussian for the controlled study.

    Without a factor the covariance is diag(scale²), allowing a scalar scale
    per location. Otherwise scale has last dimension one and the precision is
    (I + B Bᵀ) / scale². The only matrix factored is rank by rank.
    """

    def __init__(
        self,
        loc: torch.Tensor,
        scale: torch.Tensor,
        factor: torch.Tensor | None = None,
    ) -> None:
        """Store encoder outputs and precompute the small precision factorization."""
        self.loc = loc
        self.scale = scale
        self.factor = factor
        self.dim = loc.shape[-1]
        half_logdet = -scale.expand_as(loc).log().sum(-1)
        if factor is not None:
            identity = torch.eye(factor.shape[-1], dtype=loc.dtype, device=loc.device)
            self.chol = torch.linalg.cholesky(identity + factor.mT @ factor)
            half_logdet = half_logdet + self.chol.diagonal(dim1=-2, dim2=-1).log().sum(
                -1
            )
        self.log_normalizer = half_logdet - self.dim / 2 * math.log(2 * math.pi)

    def _project(self, z: torch.Tensor) -> torch.Tensor:
        assert self.factor is not None
        return torch.einsum("...dr,...d->...r", self.factor, z)

    def _whiten(self, z: torch.Tensor) -> torch.Tensor:
        diagonal = z / self.scale
        if self.factor is None:
            return diagonal
        return torch.cat((diagonal, self._project(diagonal)), dim=-1)

    def rsample(self, sample_shape: tuple[int, ...]) -> torch.Tensor:
        """Sample with reparameterized Gaussian noise and a small triangular solve."""
        noise = torch.randn(
            sample_shape + self.loc.shape, dtype=self.loc.dtype, device=self.loc.device
        )
        if self.factor is not None:
            projected = self._project(noise)
            auxiliary = torch.randn_like(projected)
            rhs = (projected + auxiliary).unsqueeze(-1)
            lower = torch.linalg.solve_triangular(self.chol, rhs, upper=False)
            weights = torch.linalg.solve_triangular(self.chol.mT, lower, upper=True)
            noise = noise - torch.einsum(
                "...dr,...r->...d", self.factor, weights.squeeze(-1)
            )
        return self.loc + self.scale * noise

    def log_prob(self, z: torch.Tensor) -> torch.Tensor:
        """Evaluate the Euclidean density."""
        return self.log_normalizer - 0.5 * self._whiten(z - self.loc).square().sum(-1)

    def kl_to_standard_normal(self) -> torch.Tensor:
        """Evaluate the ambient Gaussian KL analytically."""
        if self.factor is None:
            trace = self.scale.expand_as(self.loc).square().sum(-1)
        else:
            rank = self.factor.shape[-1]
            eye = torch.eye(rank, dtype=self.loc.dtype, device=self.loc.device)
            inverse_chol = torch.linalg.solve_triangular(self.chol, eye, upper=False)
            trace = self.scale.squeeze(-1).square() * (
                self.dim - rank + inverse_chol.square().sum((-2, -1))
            )
        half_logdet = self.log_normalizer + self.dim / 2 * math.log(2 * math.pi)
        return 0.5 * (trace + self.loc.square().sum(-1) - self.dim) + half_logdet

    def angular_log_prob(
        self, u: torch.Tensor, quadrature: RadialQuadrature
    ) -> torch.Tensor:
        """Integrate q(r u) r^(d-1) over positive r, differentiably in q and u."""
        whitened = self._whiten(u)
        a = whitened.square().sum(-1)
        c = (whitened * self._whiten(self.loc)).sum(-1) / a.sqrt()
        # s = sqrt(a) r. The mode s0 of the log-radius integrand solves
        # s0² - c s0 - d = 0. Use the rationalized root for c < 0.
        root = torch.hypot(c, torch.full_like(c, 2 * math.sqrt(self.dim)))
        positive = (root + c.clamp_min(0)) / 2
        negative = 2 * self.dim / (root - c.clamp_max(0))
        s0 = torch.where(c >= 0, positive, negative)
        log_radius = s0.log() - 0.5 * a.log()
        radius = log_radius.exp()
        at_mode = self.log_prob(radius[..., None] * u) + self.dim * log_radius

        width = (s0.square() + self.dim).rsqrt()
        offset = width[..., None] * quadrature.nodes
        delta = offset.expm1()
        # Center about the mode and simplify using c*s0 = s0²-d.
        relative = -0.5 * (s0[..., None] * delta).square()
        relative = relative + self.dim * (offset - delta)
        return at_mode + width.log() + (relative + quadrature.log_weights).logsumexp(-1)
