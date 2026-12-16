"""Generate labeled observations from synthetic classes on a sphere."""

from __future__ import annotations

import dataclasses
import math

import torch
from torch import distributions

from tnb_vae.distributions.von_mises_fisher import VonMisesFisher


@dataclasses.dataclass(frozen=True)
class ClassCfg:
    """Configuration for a family of labeled spherical latent variables."""

    n_classes: int


@dataclasses.dataclass(frozen=True)
class VMFConfig(ClassCfg):
    """Describe a mixture of vMF components with one component per class.

    Attributes:
        class_prior: Nonnegative weights of shape (n_classes,).
        taus: Nonnegative concentrations of shape (n_classes,).
        mus: Nonzero mean vectors of shape (n_classes, latent_dim).
            Each vector is normalized to a unit direction before sampling.
    """

    class_prior: torch.Tensor
    taus: torch.Tensor
    mus: torch.Tensor


@dataclasses.dataclass(frozen=True)
class SphericalPriorSplit:
    """Aligned class labels, unit-sphere latents, and noisy observations."""

    classes: torch.Tensor
    latents: torch.Tensor
    observed: torch.Tensor


@dataclasses.dataclass(frozen=True)
class SphericalPriorData:
    """Training and test splits generated with one observation map."""

    train: SphericalPriorSplit
    test: SphericalPriorSplit


def generate_spherical_prior_data(
    class_cfg: ClassCfg,
    n_train_samples: int = 10_000,
    n_test_samples: int = 5_000,
    latent_dim: int = 3,
    observed_dim: int = 3,
    kappa: float = 2,
) -> SphericalPriorData:
    """Generate aligned train and test splits with a shared projection.

    Each observed coordinate gets independent Gaussian noise with standard
    deviation 1/sqrt(observed_dim).
    """
    if n_train_samples < 0 or n_test_samples < 0:
        raise ValueError("Train and test sample counts must be nonnegative.")
    projection = assemble_latent_projection(latent_dim, observed_dim, kappa)
    latents, labels = assemble_latents(
        latent_dim, n_train_samples + n_test_samples, class_cfg
    )
    clean = latents @ projection.to(latents).mT
    observed = clean + torch.randn_like(clean) / math.sqrt(observed_dim)
    return SphericalPriorData(
        train=SphericalPriorSplit(
            classes=labels[:n_train_samples],
            latents=latents[:n_train_samples],
            observed=observed[:n_train_samples],
        ),
        test=SphericalPriorSplit(
            classes=labels[n_train_samples:],
            latents=latents[n_train_samples:],
            observed=observed[n_train_samples:],
        ),
    )


def assemble_latents(
    latent_dim: int, n_samples: int, class_cfg: ClassCfg
) -> tuple[torch.Tensor, torch.Tensor]:
    """Sample labeled latent vectors from the configured class family."""
    if latent_dim < 2 or n_samples < 0:
        raise ValueError("latent_dim must be at least two and n_samples nonnegative.")
    if class_cfg.n_classes < 1:
        raise ValueError("n_classes must be positive.")
    if isinstance(class_cfg, VMFConfig):
        return _assemble_vmf_latents(latent_dim, n_samples, class_cfg)
    raise TypeError(f"Unsupported class configuration: {type(class_cfg).__name__}")


def assemble_latent_projection(
    latent_dim: int, observed_dim: int, kappa: float = 2
) -> torch.Tensor:
    """Return an observation map of shape (observed_dim, latent_dim).

    For maps of rank at least two, kappa sets the ratio of the largest to
    the smallest nonzero singular value. The squared singular values sum
    to latent_dim.
    """
    if latent_dim < 2 or observed_dim < 1:
        raise ValueError("latent_dim must be at least two and observed_dim positive.")
    if not math.isfinite(kappa) or kappa < 1:
        raise ValueError("kappa must be finite and at least one.")

    rank = min(latent_dim, observed_dim)
    singular_values = torch.linspace(0, -math.log(kappa), rank).exp()
    singular_values *= math.sqrt(latent_dim) / singular_values.norm()
    u, _ = torch.linalg.qr(torch.randn(observed_dim, rank))
    v, _ = torch.linalg.qr(torch.randn(latent_dim, rank))
    return (u * singular_values) @ v.mT


def _assemble_vmf_latents(
    latent_dim: int, n_samples: int, class_cfg: VMFConfig
) -> tuple[torch.Tensor, torch.Tensor]:
    """Validate and sample one vMF component per class label."""
    shape = (class_cfg.n_classes,)
    if (
        class_cfg.class_prior.shape != shape
        or not torch.isfinite(class_cfg.class_prior).all()
        or (class_cfg.class_prior < 0).any()
        or not (class_cfg.class_prior > 0).any()
    ):
        raise ValueError("class_prior must contain one nonnegative weight per class.")
    if (
        class_cfg.taus.shape != shape
        or not torch.isfinite(class_cfg.taus).all()
        or (class_cfg.taus < 0).any()
    ):
        raise ValueError("taus must contain one finite nonnegative value per class.")
    if (
        class_cfg.mus.shape != (class_cfg.n_classes, latent_dim)
        or not class_cfg.mus.is_floating_point()
        or not torch.isfinite(class_cfg.mus).all()
        or (class_cfg.mus.abs().amax(dim=-1) == 0).any()
    ):
        raise ValueError("mus must contain one finite nonzero mean vector per class.")

    if n_samples == 0:
        labels = torch.empty(0, dtype=torch.long, device=class_cfg.mus.device)
        return class_cfg.mus.new_empty((0, latent_dim)), labels

    weights = class_cfg.class_prior.to(device=class_cfg.mus.device)
    labels = distributions.Categorical(probs=weights / weights.max()).sample(
        (n_samples,)
    )
    directions = class_cfg.mus / class_cfg.mus.abs().amax(dim=-1, keepdim=True)
    directions = directions / directions.norm(dim=-1, keepdim=True)
    concentrations = class_cfg.taus.to(class_cfg.mus)[labels]
    latents = VonMisesFisher(directions[labels], concentrations).sample()
    return latents, labels
