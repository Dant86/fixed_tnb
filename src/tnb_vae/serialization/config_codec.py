"""Encode and validate nested VAE descriptors as JSON-compatible values."""

import math
import pathlib

from tnb_vae import vae
from tnb_vae.data import embeddings, mnist
from tnb_vae.models import factory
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


def _encode_model(descriptor: factory.ProbModelDescriptor) -> dict[str, object]:
    extra: dict[str, object] = {}
    if isinstance(descriptor, bernoulli.BernoulliDescriptor):
        tag = "bernoulli"
    elif isinstance(descriptor, spherical_tnbbeta.SphericalTNBBetaDescriptor):
        tag = "spherical_tnbbeta"
    elif isinstance(descriptor, anisotropic_gaussian.AnisotropicGaussianDescriptor):
        tag = "anisotropic_gaussian"
        extra["rank"] = descriptor.rank
    elif isinstance(descriptor, anisotropic_stnb.AnisotropicSphericalTNBBetaDescriptor):
        tag = "anisotropic_stnb"
        extra["rank"] = descriptor.rank
    elif isinstance(descriptor, gaussian.GaussianDescriptor):
        tag = "gaussian"
        extra["scale"] = descriptor.scale
    elif isinstance(descriptor, power_spherical.PowerSphericalDescriptor):
        tag = "power_spherical"
    elif isinstance(descriptor, von_mises_fisher.VonMisesFisherDescriptor):
        tag = "von_mises_fisher"
    else:
        raise TypeError(f"Unsupported model descriptor: {type(descriptor).__name__}")
    backbone = descriptor.backbone
    if not isinstance(backbone, shallow_mlp.ShallowMLPDescriptor):
        raise TypeError(f"Unsupported backbone descriptor: {type(backbone).__name__}")
    return {
        **extra,
        "type": tag,
        "output_dim": descriptor.output_dim,
        "backbone": {
            "type": "shallow_mlp",
            "input_dim": backbone.input_dim,
            "output_dim": backbone.output_dim,
        },
    }


def encode_config(config: vae.VAEConfig) -> dict[str, object]:
    """Encode a full configuration without resolving paths or loading data.

    Args:
        config: Configuration to encode.

    Returns:
        JSON-compatible objects with explicit descriptor type tags.

    Raises:
        TypeError: If any descriptor type is unsupported.
    """
    dataset = config.dataset
    fields: dict[str, object] = {
        "root": str(dataset.root),
        "batch_size": dataset.batch_size,
    }
    if isinstance(dataset, mnist.MNISTDescriptor):
        fields["type"] = "mnist"
    elif isinstance(dataset, embeddings.EmbeddingDatasetDescriptor):
        fields["type"] = "embeddings"
        fields["embedding_dim"] = dataset.embedding_dim
    else:
        raise TypeError(f"Unsupported dataset descriptor: {type(dataset).__name__}")
    return {
        "posterior": _encode_model(config.posterior),
        "likelihood": _encode_model(config.likelihood),
        "dataset": fields,
    }


def _object(value: object, fields: set[str], context: str) -> dict[str, object]:
    if not isinstance(value, dict) or set(value) != fields:
        raise ValueError(f"{context} must contain exactly {sorted(fields)}.")
    return value


def _positive_int(value: object, context: str) -> int:
    if type(value) is not int or value < 1:
        raise ValueError(f"{context} must be a positive integer.")
    return value


def _decode_model(value: object) -> factory.ProbModelDescriptor:
    fields = {"type", "backbone", "output_dim"}
    if isinstance(value, dict):
        if value.get("type") == "gaussian":
            fields.add("scale")
        elif value.get("type") in ("anisotropic_gaussian", "anisotropic_stnb"):
            fields.add("rank")
    model = _object(value, fields, "Model descriptor")
    backbone = _object(
        model["backbone"], {"type", "input_dim", "output_dim"}, "Backbone descriptor"
    )
    if backbone["type"] != "shallow_mlp":
        raise ValueError(f"Unknown backbone type: {backbone['type']!r}")
    descriptor = shallow_mlp.ShallowMLPDescriptor(
        input_dim=_positive_int(backbone["input_dim"], "Backbone input_dim"),
        output_dim=_positive_int(backbone["output_dim"], "Backbone output_dim"),
    )
    output_dim = _positive_int(model["output_dim"], "Model output_dim")
    if model["type"] == "bernoulli":
        return bernoulli.BernoulliDescriptor(descriptor, output_dim)
    if model["type"] == "spherical_tnbbeta":
        return spherical_tnbbeta.SphericalTNBBetaDescriptor(descriptor, output_dim)
    if model["type"] == "power_spherical":
        return power_spherical.PowerSphericalDescriptor(descriptor, output_dim)
    if model["type"] == "von_mises_fisher":
        return von_mises_fisher.VonMisesFisherDescriptor(descriptor, output_dim)
    if model["type"] in ("anisotropic_gaussian", "anisotropic_stnb"):
        rank = model["rank"]
        rank = None if rank is None else _positive_int(rank, "Model rank")
        if model["type"] == "anisotropic_gaussian":
            return anisotropic_gaussian.AnisotropicGaussianDescriptor(
                descriptor, output_dim, rank
            )
        return anisotropic_stnb.AnisotropicSphericalTNBBetaDescriptor(
            descriptor, output_dim, rank
        )
    if model["type"] == "gaussian":
        scale = model["scale"]
        if (
            isinstance(scale, bool)
            or not isinstance(scale, (int, float))
            or not math.isfinite(scale)
            or scale <= 0
        ):
            raise ValueError("Gaussian scale must be finite and positive.")
        return gaussian.GaussianDescriptor(descriptor, output_dim, float(scale))
    raise ValueError(f"Unknown model type: {model['type']!r}")


def decode_config(value: object) -> vae.VAEConfig:
    """Validate and reconstruct a configuration from decoded JSON.

    Args:
        value: JSON-compatible configuration object.

    Returns:
        Frozen configuration and descriptor instances.

    Raises:
        ValueError: If fields, types, tags, or dimensions are invalid.
    """
    config = _object(value, {"posterior", "likelihood", "dataset"}, "VAE config")
    value = config["dataset"]
    fields = {"type", "root", "batch_size"}
    if isinstance(value, dict) and value.get("type") == "embeddings":
        fields.add("embedding_dim")
    dataset = _object(value, fields, "Dataset descriptor")
    root = dataset["root"]
    if not isinstance(root, str):
        raise ValueError("Dataset root must be a string.")
    path = pathlib.Path(root)
    size = _positive_int(dataset["batch_size"], "Dataset batch_size")
    if dataset["type"] == "mnist":
        descriptor = mnist.MNISTDescriptor(path, size)
    elif dataset["type"] == "embeddings":
        width = _positive_int(dataset["embedding_dim"], "Dataset embedding_dim")
        descriptor = embeddings.EmbeddingDatasetDescriptor(path, size, width)
    else:
        raise ValueError(f"Unknown dataset type: {dataset['type']!r}")
    return vae.VAEConfig(
        posterior=_decode_model(config["posterior"]),
        likelihood=_decode_model(config["likelihood"]),
        dataset=descriptor,
    )
