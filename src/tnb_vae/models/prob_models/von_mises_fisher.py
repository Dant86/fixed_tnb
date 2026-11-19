"""von Mises–Fisher posterior module and descriptor."""

import dataclasses

import torch
from torch import nn
from torch.nn import functional

from tnb_vae.core import math_ops
from tnb_vae.distributions import von_mises_fisher
from tnb_vae.models.backbones import factory
from tnb_vae.models.prob_models import base


@dataclasses.dataclass(frozen=True)
class VonMisesFisherDescriptor:
    """Describe a von Mises–Fisher posterior.

    Attributes:
        backbone: Feature extractor configuration.
        output_dim: Ambient sphere dimension, at least two.
    """

    backbone: factory.BackboneDescriptor
    output_dim: int

    def __post_init__(self) -> None:
        """Validate the ambient dimension."""
        if self.output_dim < 2:
            raise ValueError("Spherical output_dim must be at least two.")


class VonMisesFisherModel(base.ProbabilisticModel):
    """Predict an input-dependent direction and concentration."""

    def __init__(self, descriptor: VonMisesFisherDescriptor) -> None:
        """Build the backbone and posterior parameter heads."""
        super().__init__()
        self.descriptor = descriptor
        self.backbone = factory.build_backbone(descriptor.backbone)
        width = descriptor.backbone.output_dim
        self.mu = nn.Linear(width, descriptor.output_dim)
        self.concentration = nn.Linear(width, 1)

    def distribution(self, inputs: torch.Tensor) -> von_mises_fisher.VonMisesFisher:
        """Return a spherical cap for each observation."""
        hidden = self.backbone(inputs)
        direction = math_ops.unit_direction(self.mu(hidden))
        concentration = functional.softplus(self.concentration(hidden).squeeze(-1))
        return von_mises_fisher.VonMisesFisher(direction, concentration)
