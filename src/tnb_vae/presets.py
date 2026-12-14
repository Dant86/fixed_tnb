"""Named, instantiated VAE configuration presets."""

import dataclasses
import pathlib

from tnb_vae import vae
from tnb_vae.data import embeddings, mnist
from tnb_vae.models.backbones import shallow_mlp
from tnb_vae.models.prob_models import (
    anisotropic_gaussian,
    anisotropic_stnb,
    bernoulli,
    gaussian,
    power_spherical,
    spherical_tnbbeta,
    von_mises_fisher,
)
from tnb_vae.utils import registration

CONFIG_REGISTRY: registration.Registry[vae.VAEConfig] = registration.Registry()
CONFIG_REGISTRY.register(
    "mnist_vae",
    vae.VAEConfig(
        posterior=spherical_tnbbeta.SphericalTNBBetaDescriptor(
            backbone=shallow_mlp.ShallowMLPDescriptor(784, 128), output_dim=3
        ),
        likelihood=bernoulli.BernoulliDescriptor(
            backbone=shallow_mlp.ShallowMLPDescriptor(3, 128), output_dim=784
        ),
        dataset=mnist.MNISTDescriptor(pathlib.Path("data/mnist")),
    ),
)


_MNIST = CONFIG_REGISTRY["mnist_vae"]
_MNIST_ENCODER = _MNIST.posterior.backbone
_MNIST_LATENT_DIM = _MNIST.posterior.output_dim
for _structure, _rank in (("diagonal", None), ("low_rank", 1)):
    CONFIG_REGISTRY.register(
        f"mnist_vae_anisotropic_gaussian_{_structure}",
        dataclasses.replace(
            _MNIST,
            posterior=anisotropic_gaussian.AnisotropicGaussianDescriptor(
                _MNIST_ENCODER, _MNIST_LATENT_DIM, _rank
            ),
        ),
    )
    CONFIG_REGISTRY.register(
        f"mnist_vae_anisotropic_stnb_{_structure}",
        dataclasses.replace(
            _MNIST,
            posterior=anisotropic_stnb.AnisotropicSphericalTNBBetaDescriptor(
                _MNIST_ENCODER, _MNIST_LATENT_DIM, _rank
            ),
        ),
    )


_LANGUAGE = embeddings.EmbeddingDatasetDescriptor(pathlib.Path("data/language"))
for _dim in (3, 16):
    _encoder = shallow_mlp.ShallowMLPDescriptor(_LANGUAGE.embedding_dim, 128)
    _decoder = gaussian.GaussianDescriptor(
        shallow_mlp.ShallowMLPDescriptor(_dim, 128), _LANGUAGE.embedding_dim
    )
    for _family, _posterior in (
        ("tnbbeta", spherical_tnbbeta.SphericalTNBBetaDescriptor(_encoder, _dim)),
        ("vmf", von_mises_fisher.VonMisesFisherDescriptor(_encoder, _dim)),
        ("power_spherical", power_spherical.PowerSphericalDescriptor(_encoder, _dim)),
    ):
        _suffix = "" if _dim == 3 else f"_d{_dim}"
        CONFIG_REGISTRY.register(
            f"language_{_family}{_suffix}",
            vae.VAEConfig(posterior=_posterior, likelihood=_decoder, dataset=_LANGUAGE),
        )
