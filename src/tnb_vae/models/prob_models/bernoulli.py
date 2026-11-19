"""Bernoulli likelihood module and descriptor."""

import dataclasses

import torch
from torch import distributions, nn

from tnb_vae.models.backbones import factory
from tnb_vae.models.prob_models import base


@dataclasses.dataclass(frozen=True)
class BernoulliDescriptor:
    """Describe a Bernoulli model.

    Attributes:
        backbone: Feature extractor configuration.
        output_dim: Number of independent Bernoulli outputs.
    """

    backbone: factory.BackboneDescriptor
    output_dim: int

    def __post_init__(self) -> None:
        """Validate the descriptor dimensions."""
        if self.output_dim < 1:
            raise ValueError("output_dim must be positive.")


class BernoulliModel(base.ProbabilisticModel):
    """Predict Bernoulli logits with a registered backbone and head."""

    def __init__(self, descriptor: BernoulliDescriptor) -> None:
        """Initialize parameters from the nested descriptor."""
        super().__init__()
        self.descriptor = descriptor
        self.backbone = factory.build_backbone(descriptor.backbone)
        self.logits = nn.Linear(descriptor.backbone.output_dim, descriptor.output_dim)

    def distribution(self, inputs: torch.Tensor) -> distributions.Bernoulli:
        """Return elementwise Bernoulli distributions for the input batch."""
        return distributions.Bernoulli(logits=self.logits(self.backbone(inputs)))
