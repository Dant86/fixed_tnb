"""Spherical TNBBeta posterior module and descriptor."""

import dataclasses

import torch
from torch import nn

from tnb_vae.distributions import sphericaltnbbeta
from tnb_vae.models.backbones import factory
from tnb_vae.models.prob_models import base


@dataclasses.dataclass(frozen=True)
class SphericalTNBBetaDescriptor:
    """Describe a spherical posterior.

    Attributes:
        backbone: Feature extractor configuration.
        output_dim: Ambient dimension of the sphere, at least two.
    """

    backbone: factory.BackboneDescriptor
    output_dim: int

    def __post_init__(self) -> None:
        """Validate the descriptor dimensions."""
        if self.output_dim < 2:
            raise ValueError("Spherical output_dim must be at least two.")


class SphericalTNBBetaModel(base.ProbabilisticModel):
    """Predict scalar shape parameters and a unit mean direction."""

    def __init__(self, descriptor: SphericalTNBBetaDescriptor) -> None:
        """Initialize the backbone and registered projection heads."""
        super().__init__()
        self.descriptor = descriptor
        self.backbone = factory.build_backbone(descriptor.backbone)
        hidden_dim = descriptor.backbone.output_dim
        self.p = nn.Linear(hidden_dim, 1)
        self.q = nn.Linear(hidden_dim, 1)
        self.mu = nn.Linear(hidden_dim, descriptor.output_dim)

    def distribution(self, inputs: torch.Tensor) -> sphericaltnbbeta.SphericalTNBBeta:
        """Return a valid spherical distribution with the input batch shape."""
        hidden = self.backbone(inputs)
        p, q, mu = _constrain_parameters(
            self.p(hidden), self.q(hidden), self.mu(hidden)
        )
        return sphericaltnbbeta.SphericalTNBBeta(p, q, mu)


def _constrain_parameters(
    raw_p: torch.Tensor, raw_q: torch.Tensor, raw_mu: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    epsilon = torch.finfo(raw_mu.dtype).eps
    p = raw_p.squeeze(-1).sigmoid().clamp(epsilon, 1 - epsilon)
    q = raw_q.squeeze(-1).sigmoid().clamp(max=1 - epsilon)
    norm = raw_mu.norm(dim=-1, keepdim=True)
    fallback = torch.zeros_like(raw_mu)
    fallback[..., 0] = 1
    mu = torch.where(norm > epsilon, raw_mu / norm.clamp_min(epsilon), fallback)
    return p, q, mu
