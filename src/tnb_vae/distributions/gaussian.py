"""Reparameterizable Euclidean Gaussian baselines."""

import torch
from torch import distributions


def isotropic_gaussian(
    loc: torch.Tensor,
    scale: float | torch.Tensor,
    validate_args: bool | None = None,
) -> distributions.Independent:
    """Use a positive scalar standard deviation per broadcast batch element."""
    scalar = torch.as_tensor(scale, device=loc.device, dtype=loc.dtype)
    return distributions.Independent(
        distributions.Normal(loc, scalar.unsqueeze(-1), validate_args=validate_args),
        1,
        validate_args=validate_args,
    )


def diagonal_gaussian(
    loc: torch.Tensor,
    scale: torch.Tensor,
    validate_args: bool | None = None,
) -> distributions.Independent:
    """Use positive standard deviations with shape [..., d] for loc [..., d]."""
    return distributions.Independent(
        distributions.Normal(loc, scale.to(loc), validate_args=validate_args),
        1,
        validate_args=validate_args,
    )


def low_rank_gaussian(
    loc: torch.Tensor,
    scale: torch.Tensor,
    factor: torch.Tensor,
    validate_args: bool | None = None,
) -> distributions.LowRankMultivariateNormal:
    """Use covariance diag(scale²) + factor factorᵀ with factor [..., d, r]."""
    scale = scale.to(loc)
    if validate_args is None:
        validate_args = distributions.Distribution._validate_args
    if validate_args and not ((scale > 0) & scale.isfinite()).all():
        raise ValueError("scale must contain finite positive standard deviations.")
    return distributions.LowRankMultivariateNormal(
        loc, factor.to(loc), scale.square(), validate_args=validate_args
    )
