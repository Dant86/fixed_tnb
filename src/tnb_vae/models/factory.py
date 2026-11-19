"""Construct probabilistic models from their typed descriptors."""

from tnb_vae.models.prob_models import (
    base,
    bernoulli,
    gaussian,
    power_spherical,
    spherical_tnbbeta,
    von_mises_fisher,
)

type ProbModelDescriptor = (
    bernoulli.BernoulliDescriptor
    | gaussian.GaussianDescriptor
    | power_spherical.PowerSphericalDescriptor
    | spherical_tnbbeta.SphericalTNBBetaDescriptor
    | von_mises_fisher.VonMisesFisherDescriptor
)


def build_prob_model(descriptor: ProbModelDescriptor) -> base.ProbabilisticModel:
    """Construct a fresh probabilistic module.

    Args:
        descriptor: Model configuration including its backbone.

    Returns:
        A module whose parameters are independent of previous builds.

    Raises:
        TypeError: If the descriptor type is unsupported.
    """
    if isinstance(descriptor, bernoulli.BernoulliDescriptor):
        return bernoulli.BernoulliModel(descriptor)
    if isinstance(descriptor, spherical_tnbbeta.SphericalTNBBetaDescriptor):
        return spherical_tnbbeta.SphericalTNBBetaModel(descriptor)
    if isinstance(descriptor, gaussian.GaussianDescriptor):
        return gaussian.GaussianModel(descriptor)
    if isinstance(descriptor, power_spherical.PowerSphericalDescriptor):
        return power_spherical.PowerSphericalModel(descriptor)
    if isinstance(descriptor, von_mises_fisher.VonMisesFisherDescriptor):
        return von_mises_fisher.VonMisesFisherModel(descriptor)
    raise TypeError(f"Unsupported model descriptor: {type(descriptor).__name__}")
