"""Anisotropic Gaussian posterior module and descriptor."""

import dataclasses

import torch
from torch import distributions, nn

from tnb_vae.distributions import diagonal_gaussian, low_rank_gaussian
from tnb_vae.models.backbones import factory
from tnb_vae.models.prob_models import base


@dataclasses.dataclass(frozen=True)
class AnisotropicGaussianDescriptor:
    """Describe a Gaussian posterior with diagonal or low-rank covariance.

    Attributes:
        backbone: Feature extractor configuration.
        output_dim: Number of latent coordinates.
        rank: Covariance factor width, or None for diagonal covariance.
    """

    backbone: factory.BackboneDescriptor
    output_dim: int
    rank: int | None = None

    def __post_init__(self) -> None:
        """Validate the latent dimension and optional rank."""
        if self.output_dim < 1:
            raise ValueError("Gaussian output_dim must be positive.")
        if self.rank is not None and (
            type(self.rank) is not int or not 1 <= self.rank <= self.output_dim
        ):
            raise ValueError("Gaussian rank must be between one and output_dim.")


class AnisotropicGaussianModel(base.ProbabilisticModel):
    """Predict the mean, diagonal scales, and optional covariance factor."""

    def __init__(self, descriptor: AnisotropicGaussianDescriptor) -> None:
        """Build the backbone and register the Gaussian projection heads."""
        super().__init__()
        self.descriptor = descriptor
        self.backbone = factory.build_backbone(descriptor.backbone)
        hidden_dim = descriptor.backbone.output_dim
        dim = descriptor.output_dim
        self.loc = nn.Linear(hidden_dim, dim)
        self.log_scale = nn.Linear(hidden_dim, dim)
        self.factor = (
            nn.Linear(hidden_dim, dim * descriptor.rank)
            if descriptor.rank is not None
            else None
        )

    def distribution(
        self, inputs: torch.Tensor
    ) -> distributions.Independent | distributions.LowRankMultivariateNormal:
        """Return a Gaussian with one vector event per input."""
        hidden = self.backbone(inputs)
        loc = self.loc(hidden)
        scale = self.log_scale(hidden).clamp(-7, 5).exp()
        rank = self.descriptor.rank
        if self.factor is None or rank is None:
            return diagonal_gaussian(loc, scale)
        factor = self.factor(hidden).unflatten(-1, (self.descriptor.output_dim, rank))
        return low_rank_gaussian(loc, scale, factor)
