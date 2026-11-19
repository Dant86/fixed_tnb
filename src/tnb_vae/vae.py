"""VAE configuration and composition of probabilistic encoder and decoder."""

import dataclasses

import torch
from torch import distributions, nn

from tnb_vae.data import factory as data_factory
from tnb_vae.models import factory as model_factory


@dataclasses.dataclass(frozen=True)
class VAEConfig:
    """Describe a VAE experiment without allocating modules or loading data.

    Attributes:
        posterior: Encoder distribution and nested backbone descriptor.
        likelihood: Decoder distribution and nested backbone descriptor.
        dataset: Prepared dataset location and batching descriptor.
    """

    posterior: model_factory.ProbModelDescriptor
    likelihood: model_factory.ProbModelDescriptor
    dataset: data_factory.DatasetDescriptor


class VAE(nn.Module):
    """Compose a posterior and likelihood without constructing a dataset.

    Attributes:
        config: Immutable architecture and dataset descriptors.
        posterior: Registered probabilistic encoder module.
        likelihood: Registered probabilistic decoder module.
    """

    def __init__(self, config: VAEConfig) -> None:
        """Build independent modules from a VAE configuration.

        Args:
            config: Nested model and dataset descriptors.

        Raises:
            ValueError: If encoder and decoder latent dimensions disagree.
        """
        super().__init__()
        if config.posterior.output_dim != config.likelihood.backbone.input_dim:
            raise ValueError("Posterior and likelihood latent dimensions must match.")
        self.config = config
        self.posterior = model_factory.build_prob_model(config.posterior)
        self.likelihood = model_factory.build_prob_model(config.likelihood)

    def encode(self, inputs: torch.Tensor) -> distributions.Distribution:
        """Return the posterior distribution for an input batch."""
        return self.posterior.distribution(inputs)

    def decode(self, latent: torch.Tensor) -> distributions.Distribution:
        """Return the likelihood distribution for latent samples."""
        return self.likelihood.distribution(latent)

    def forward(
        self, inputs: torch.Tensor, sample_shape: tuple[int, ...] = ()
    ) -> distributions.Distribution:
        """Encode, reparameterize, and decode an input batch.

        Args:
            inputs: Observations with trailing feature dimension.
            sample_shape: Optional leading Monte Carlo sample dimensions.

        Returns:
            A likelihood distribution conditioned on posterior samples.

        Raises:
            NotImplementedError: If the posterior lacks reparameterized sampling.
        """
        return self.decode(self.encode(inputs).rsample(torch.Size(sample_shape)))
