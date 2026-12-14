"""Anisotropic spherical TNBBeta posterior module and descriptor."""

import dataclasses

import torch
from torch import nn

from tnb_vae.distributions import AnisotropicSphericalTNBBeta
from tnb_vae.models.backbones import factory
from tnb_vae.models.prob_models import base, spherical_tnbbeta


@dataclasses.dataclass(frozen=True)
class AnisotropicSphericalTNBBetaDescriptor:
    """Describe a spherical posterior with anisotropy in its tangent frame.

    Attributes:
        backbone: Feature extractor configuration.
        output_dim: Ambient dimension of the sphere, at least two.
        rank: Precision factor width, or None for diagonal tangent precision.
    """

    backbone: factory.BackboneDescriptor
    output_dim: int
    rank: int | None = None

    def __post_init__(self) -> None:
        """Validate the ambient dimension and optional tangent rank."""
        if self.output_dim < 2:
            raise ValueError("Spherical output_dim must be at least two.")
        if self.rank is not None and (
            type(self.rank) is not int or not 1 <= self.rank < self.output_dim
        ):
            raise ValueError("STNB rank must be between one and output_dim minus one.")


class AnisotropicSphericalTNBBetaModel(base.ProbabilisticModel):
    """Predict spherical shape parameters and the tangent precision parameters."""

    def __init__(self, descriptor: AnisotropicSphericalTNBBetaDescriptor) -> None:
        """Build the backbone and register the STNB projection heads."""
        super().__init__()
        self.descriptor = descriptor
        self.backbone = factory.build_backbone(descriptor.backbone)
        hidden_dim = descriptor.backbone.output_dim
        self.p = nn.Linear(hidden_dim, 1)
        self.q = nn.Linear(hidden_dim, 1)
        self.mu = nn.Linear(hidden_dim, descriptor.output_dim)
        width = (descriptor.output_dim - 1) * (descriptor.rank or 1)
        self.tangent = nn.Linear(hidden_dim, width)

    def distribution(self, inputs: torch.Tensor) -> AnisotropicSphericalTNBBeta:
        """Return a spherical distribution with one vector event per input."""
        hidden = self.backbone(inputs)
        p, q, mu = spherical_tnbbeta._constrain_parameters(
            self.p(hidden), self.q(hidden), self.mu(hidden)
        )
        tangent = self.tangent(hidden)
        rank = self.descriptor.rank
        if rank is None:
            return AnisotropicSphericalTNBBeta(p, q, mu, diagonal=tangent.clamp(-8, 8))
        factor = tangent.unflatten(-1, (self.descriptor.output_dim - 1, rank))
        return AnisotropicSphericalTNBBeta(p, q, mu, low_rank=factor)
