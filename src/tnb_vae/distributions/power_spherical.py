"""Power Spherical distribution of De Cao and Aziz (2020)."""

import math

import torch
from torch import distributions

from tnb_vae.distributions import _spherical


class PowerSpherical(_spherical.SphericalCap):
    """Represent a spherical cap using an affine Beta latitude."""

    def rsample(
        self,
        sample_shape: torch.Size | list[int] | tuple[int, ...] = (),
    ) -> torch.Tensor:
        """Draw differentiable unit vectors with the requested sample shape."""
        alpha, beta = self._beta_parameters()
        value = distributions.Beta(alpha, beta).rsample(torch.Size(sample_shape))
        return self._lift(value.log() - torch.log1p(-value))

    def log_prob(self, value: torch.Tensor) -> torch.Tensor:
        """Evaluate the normalized surface log density."""
        if self._validate_args:
            self._validate_sample(value)
        dot = (self.mean_direction * value).sum(-1).clamp(-1, 1)
        scale = self.concentration.double()
        base = (1 + dot.double()).clamp_min(torch.finfo(torch.float64).tiny)
        term = scale * base.log()
        term = term.masked_fill((dot == -1) & (scale > 0), -torch.inf)
        alpha, beta = self._beta_parameters()
        return (term - self._log_normalizer(alpha.double(), beta.double())).to(
            dot.dtype
        )

    def kl_to_uniform(self) -> torch.Tensor:
        """Return the analytic per-example KL to the uniform sphere."""
        alpha, beta = (value.double() for value in self._beta_parameters())
        scale = self.concentration.double()
        expected_log = math.log(2) + torch.digamma(alpha) - torch.digamma(alpha + beta)
        kl = _spherical.log_surface_area(self.dim) - self._log_normalizer(alpha, beta)
        return (kl + scale * expected_log).clamp_min(0).to(self.concentration.dtype)

    def _beta_parameters(self) -> tuple[torch.Tensor, torch.Tensor]:
        scale = self.concentration.double()
        beta = torch.full_like(scale, (self.dim - 1) / 2)
        return beta + scale, beta

    @staticmethod
    def _log_normalizer(alpha: torch.Tensor, beta: torch.Tensor) -> torch.Tensor:
        return (
            (alpha + beta) * math.log(2)
            + beta * math.log(math.pi)
            + torch.lgamma(alpha)
            - torch.lgamma(alpha + beta)
        )
