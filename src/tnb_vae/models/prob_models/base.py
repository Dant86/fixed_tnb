"""Common interface for trainable probabilistic modules."""

import abc

import torch
from torch import distributions, nn


class ProbabilisticModel(nn.Module, abc.ABC):
    """Map input features to a probability distribution."""

    @abc.abstractmethod
    def distribution(self, inputs: torch.Tensor) -> distributions.Distribution:
        """Return the conditional distribution for the given inputs."""

    def forward(self, inputs: torch.Tensor) -> distributions.Distribution:
        """Return the conditional distribution through the module interface."""
        return self.distribution(inputs)
