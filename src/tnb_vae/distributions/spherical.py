"""Interface shared by spherical posterior families."""

import abc

import torch
from torch import distributions


class SphericalPosterior(distributions.Distribution, abc.ABC):
    """A reparameterizable spherical posterior with analytic KL to uniform."""

    has_rsample = True

    @property
    @abc.abstractmethod
    def mean_direction(self) -> torch.Tensor:
        """Return the unit axis of the posterior."""

    @abc.abstractmethod
    def kl_to_uniform(self) -> torch.Tensor:
        """Return one KL divergence per batch item."""
