"""Class directions and concentration calibration for the vMF study."""

import math

import torch

from apps.studies.sphere_classes.dataset import VMFConfig


def calibrate_taus(
    latent_dim: int, n_classes: int, overlap: float, tau_ratio: float
) -> torch.Tensor:
    """Set the mean 45-degree cap spill and the max-to-min concentration ratio."""
    multipliers = torch.linspace(
        0, math.log(tau_ratio), n_classes, dtype=torch.float64
    ).exp()

    # The polar-angle density is proportional to exp(tau*cos(theta))*sin(theta)^(d-2).
    bins = 2048
    theta = (torch.arange(bins, dtype=torch.float64) + 0.5) * (math.pi / bins)
    log_area = (latent_dim - 2) * theta.sin().log()
    cosine = theta.cos() - 1

    def mean_spill(scale: float) -> float:
        scores = log_area + (scale * multipliers[:, None]) * cosine
        outside = scores[:, bins // 4 :].logsumexp(-1)
        return (outside - scores.logsumexp(-1)).exp().mean().item()

    max_overlap = mean_spill(0)
    if not 0 < overlap < max_overlap:
        raise ValueError(
            f"overlap must be positive and below {max_overlap:.6f} for this d."
        )

    low, high = 0.0, 1.0
    while mean_spill(high) > overlap:
        high *= 2
    for _ in range(45):
        mid = (low + high) / 2
        if mean_spill(mid) > overlap:
            low = mid
        else:
            high = mid

    return (multipliers * ((low + high) / 2)).float()


def make_vmf_config(
    *,
    latent_dim: int,
    n_classes: int,
    class_layout: str,
    imbalance: float,
    overlap: float,
    tau_ratio: float,
    seed: int,
) -> VMFConfig:
    """Build a fixed basis mixture and independently permute weights and taus."""
    if latent_dim < 2 or n_classes < 2:
        raise ValueError("latent_dim and n_classes must both be at least two.")
    n_axes = (n_classes + 1) // 2 if class_layout == "signed" else n_classes
    if n_axes > latent_dim:
        raise ValueError(
            f"{class_layout} layout cannot fit {n_classes} classes "
            f"in {latent_dim} dimensions."
        )

    axes = torch.eye(latent_dim)[:n_axes]
    mus = torch.cat((axes, -axes))[:n_classes] if class_layout == "signed" else axes
    weights = torch.linspace(0, -math.log(imbalance), n_classes).softmax(0)
    taus = calibrate_taus(latent_dim, n_classes, overlap, tau_ratio)
    rng = torch.Generator().manual_seed(seed)
    return VMFConfig(
        n_classes=n_classes,
        class_prior=weights[torch.randperm(n_classes, generator=rng)],
        taus=taus[torch.randperm(n_classes, generator=rng)],
        mus=mus,
    )
