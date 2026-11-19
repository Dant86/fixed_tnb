"""Fixed-scale Gaussian likelihood for frozen embedding reconstruction."""

import dataclasses
import math

import torch
from torch import distributions, nn

from tnb_vae.models.backbones import factory
from tnb_vae.models.prob_models import base


@dataclasses.dataclass(frozen=True)
class GaussianDescriptor:
    """Describe a Gaussian observation model.

    Attributes:
        backbone: Latent feature extractor.
        output_dim: Number of observed coordinates.
        scale: Fixed standard deviation of each coordinate.
    """

    backbone: factory.BackboneDescriptor
    output_dim: int
    scale: float = 1.0

    def __post_init__(self) -> None:
        """Validate dimensions and the observation scale."""
        if self.output_dim < 1 or not math.isfinite(self.scale) or self.scale <= 0:
            raise ValueError(
                "Gaussian output_dim and scale must be finite and positive."
            )


class GaussianModel(base.ProbabilisticModel):
    """Decode latent points into means of elementwise normal distributions."""

    def __init__(self, descriptor: GaussianDescriptor) -> None:
        """Initialize a decoder and its registered mean projection."""
        super().__init__()
        self.descriptor = descriptor
        self.backbone = factory.build_backbone(descriptor.backbone)
        self.mean = nn.Linear(descriptor.backbone.output_dim, descriptor.output_dim)

    def distribution(self, inputs: torch.Tensor) -> distributions.Normal:
        """Return one normal distribution per observation coordinate."""
        mean = self.mean(self.backbone(inputs))
        return distributions.Normal(mean, self.descriptor.scale)
