"""Shallow multilayer perceptron backbone and its configuration."""

import dataclasses

import torch
from torch import nn


@dataclasses.dataclass(frozen=True)
class ShallowMLPDescriptor:
    """Describe a two-layer ReLU backbone.

    Attributes:
        input_dim: Number of input features.
        output_dim: Width of both hidden layers and the output.
    """

    input_dim: int
    output_dim: int

    def __post_init__(self) -> None:
        """Validate the descriptor dimensions."""
        if self.input_dim < 1 or self.output_dim < 1:
            raise ValueError("Backbone dimensions must be positive.")


class ShallowMLPBackbone(nn.Module):
    """Transform features using two linear layers with ReLU activations."""

    def __init__(self, descriptor: ShallowMLPDescriptor) -> None:
        """Initialize the backbone from its descriptor."""
        super().__init__()
        self.descriptor = descriptor
        self.mod = nn.Sequential(
            nn.Linear(descriptor.input_dim, descriptor.output_dim),
            nn.ReLU(),
            nn.Linear(descriptor.output_dim, descriptor.output_dim),
            nn.ReLU(),
        )

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        """Return features with the descriptor's output dimension."""
        return self.mod(inputs)
