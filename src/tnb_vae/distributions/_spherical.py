"""Shared batching and tangent geometry for spherical cap distributions."""

import math

import torch
from torch.distributions import constraints

from tnb_vae.core import math_ops
from tnb_vae.distributions import spherical


class _UnitSphere(constraints.Constraint):
    event_dim = 1

    def check(self, value: torch.Tensor) -> torch.Tensor:
        return torch.isclose(value.norm(dim=-1), torch.ones_like(value[..., 0]))


class SphericalCap(spherical.SphericalPosterior):
    """Base for distributions with a direction and scalar concentration."""

    has_rsample = True

    @property
    def arg_constraints(self) -> dict[str, constraints.Constraint]:
        """Return the direction and concentration constraints."""
        return {
            "mean_direction": _UnitSphere(),
            "concentration": constraints.nonnegative,
        }

    @property
    def support(self) -> constraints.Constraint:
        """Return the unit sphere constraint."""
        return _UnitSphere()

    def __init__(
        self,
        mean_direction: torch.Tensor,
        concentration: torch.Tensor | float,
        validate_args: bool | None = None,
    ) -> None:
        """Broadcast unit directions and nonnegative concentrations."""
        if mean_direction.ndim == 0 or mean_direction.shape[-1] < 2:
            raise ValueError("A mean direction must have at least two components.")
        if not mean_direction.is_floating_point():
            raise ValueError("Mean directions must be floating-point tensors.")
        self.dim = mean_direction.shape[-1]
        scale = torch.as_tensor(
            concentration, dtype=mean_direction.dtype, device=mean_direction.device
        )
        if not torch.isfinite(scale).all():
            raise ValueError("Concentration must be finite.")
        batch = math_ops.broadcast_shapes(mean_direction.shape[:-1], scale.shape)
        self._direction = mean_direction.expand(batch + (self.dim,))
        self.concentration = scale.expand(batch)
        super().__init__(batch, torch.Size((self.dim,)), validate_args=validate_args)

    @property
    def mean_direction(self) -> torch.Tensor:
        """Return the unit axes broadcast to the batch shape."""
        return self._direction

    def _lift(self, latitude_logit: torch.Tensor) -> torch.Tensor:
        direction = self.mean_direction
        tangent = torch.randn(
            latitude_logit.shape + (self.dim - 1,),
            dtype=direction.dtype,
            device=direction.device,
        )
        tangent = tangent / tangent.norm(dim=-1, keepdim=True).clamp_min(
            torch.finfo(tangent.dtype).tiny
        )
        return math_ops.householder_reflection(
            direction, tangent, latitude_logit.to(direction.dtype)
        )


def log_surface_area(dim: int) -> float:
    """Return the log surface area of the unit sphere in ambient dimension dim."""
    return math.log(2) + dim / 2 * math.log(math.pi) - math.lgamma(dim / 2)
