"""Von Mises-Fisher density and Wood rejection sampler on the unit sphere."""

import math

import torch
from scipy import special
from torch import distributions

from tnb_vae.distributions import _spherical


class VonMisesFisher(_spherical.SphericalCap):
    """Represent a spherical exponential density centered on a unit direction."""

    def rsample(
        self,
        sample_shape: torch.Size | list[int] | tuple[int, ...] = (),
    ) -> torch.Tensor:
        """Draw unit vectors using Wood's exact rejection envelope.

        Gradients backpropagate through the accepted proposal transform. As
        in the reference S-VAE implementation, the rejection correction to
        the concentration gradient is omitted.
        """
        shape = torch.Size(sample_shape) + self.batch_shape
        kappa = self.concentration.double().expand(shape)
        d = self.dim - 1
        with torch.no_grad():
            detached = kappa.detach()
            b = d / (
                torch.hypot(2 * detached, torch.full_like(detached, d)) + 2 * detached
            )
            x = (1 - b) / (1 + b)
            beta = distributions.Beta(
                detached.new_tensor(d / 2), detached.new_tensor(d / 2)
            )
            accepted = torch.zeros(shape, device=kappa.device, dtype=torch.bool)
            draw = torch.zeros_like(kappa)
            # Wood's acceptance condition expressed in terms of the Beta proposal.
            for _ in range(1_000):
                candidate = beta.sample(shape)
                denom = 1 - (1 - b) * candidate
                w = 1 - 2 * b * candidate / denom
                log_ratio = detached * (w - x) + d * (
                    torch.log1p(-x * w) - torch.log1p(-x.square())
                )
                take = ~accepted & (log_ratio >= torch.rand_like(kappa).log())
                draw = torch.where(take, candidate, draw)
                accepted = accepted | take
                if bool(accepted.all()):
                    break
            else:
                raise RuntimeError(
                    "vMF rejection sampler exhausted its proposal budget."
                )

        b = d / (torch.hypot(2 * kappa, torch.full_like(kappa, d)) + 2 * kappa)
        # (1+w)/(1-w) = (1-draw)/(b*draw), without subtracting near a pole.
        return self._lift(torch.log1p(-draw) - draw.log() - b.log())

    def log_prob(self, value: torch.Tensor) -> torch.Tensor:
        """Evaluate the normalized surface log density."""
        if self._validate_args:
            self._validate_sample(value)
        kappa = self.concentration.double()
        log_partition, _ = self._partition_and_ratio(kappa)
        dot = (value * self.mean_direction).sum(-1)
        return (kappa * dot - log_partition).to(dot.dtype)

    def kl_to_uniform(self) -> torch.Tensor:
        """Return the analytic per-example KL to the uniform sphere."""
        kappa = self.concentration.double()
        log_partition, ratio = self._partition_and_ratio(kappa)
        return (
            (kappa * ratio - log_partition + _spherical.log_surface_area(self.dim))
            .clamp_min(0)
            .to(self.concentration.dtype)
        )

    def _partition_and_ratio(
        self,
        kappa: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        # Evaluate scaled Bessel functions on CPU, and attach their analytic
        # first derivatives on the original device. A series avoids 0/0 at zero.
        detached = kappa.detach()
        safe = detached.clamp_min(1e-3)
        order = self.dim / 2 - 1
        cpu = safe.cpu().numpy()
        ive = torch.as_tensor(special.ive(order, cpu), device=kappa.device)
        next_ive = torch.as_tensor(special.ive(order + 1, cpu), device=kappa.device)
        small = detached < 1e-3
        ratio = torch.where(small, detached / self.dim, next_ive / ive)
        area = _spherical.log_surface_area(self.dim)
        partition = torch.where(
            small,
            area + detached.square() / (2 * self.dim),
            self.dim / 2 * math.log(2 * math.pi)
            + safe
            + ive.log()
            - order * safe.log(),
        )
        ratio_grad = torch.where(
            small,
            torch.full_like(kappa, 1 / self.dim),
            1 - ratio.square() - (self.dim - 1) * ratio / safe,
        )
        delta = kappa - detached
        return partition + ratio * delta, ratio + ratio_grad * delta
