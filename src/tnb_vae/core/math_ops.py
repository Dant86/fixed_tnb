"""Common mathematical operations."""

from __future__ import annotations

import typing

import torch
from torch.nn import functional


def householder_reflection(
    mu: torch.Tensor, xi: torch.Tensor, ell: torch.Tensor
) -> torch.Tensor:
    """Construct a unit vector from a mean, tangent, and latitude.

    See algorithm 1.

    Args:
        mu: Unit norm mean direction with shape [..., d].
        xi: Unit norm tangent direction with shape [..., d - 1].
        ell: logit((t + 1) / 2)

    Returns:
        A unit norm vector x with shape [..., d].
    """
    t = torch.tanh(ell / 2)

    # Mathematically equivalent to sqrt(1 - t^2)
    rho = 2 * torch.exp(-(functional.softplus(ell) + functional.softplus(-ell)) / 2)

    z = torch.cat([t.unsqueeze(-1), rho.unsqueeze(-1) * xi], dim=-1)
    return apply_householder_frame(mu, z)


def apply_householder_frame(mu: torch.Tensor, value: torch.Tensor) -> torch.Tensor:
    """Apply the symmetric orthogonal frame taking the first basis vector to mu."""
    e1 = torch.zeros_like(mu)
    e1[..., 0] = 1

    sign = torch.where(
        mu[..., :1] >= 0,
        torch.ones_like(mu[..., :1]),
        -torch.ones_like(mu[..., :1]),
    )

    u = e1 + sign * mu
    u = u / vector_norm(u, dim=-1, keepdim=True)

    x = value - 2 * (u * value).sum(dim=-1, keepdim=True) * u

    return -sign * x


def log_beta(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """Calculate log B(a, b) using the log gamma implementation.

    Args:
        a: A tensor.
        b: A tensor with the same shape as `a`.

    Returns:
        A tensor with the same shape as the input tensors.
    """
    return torch.lgamma(a) + torch.lgamma(b) - torch.lgamma(a + b)


def vector_norm(
    value: torch.Tensor, dim: int = -1, keepdim: bool = False
) -> torch.Tensor:
    """Typed boundary for PyTorch's dynamically exported vector norm."""
    result = torch.linalg.vector_norm(value, dim=dim, keepdim=keepdim)  # pyright: ignore[reportUnknownMemberType, reportUnknownVariableType]
    return typing.cast(torch.Tensor, result)


def broadcast_shapes(*shapes: torch.Size) -> torch.Size:
    """Typed boundary for PyTorch's unannotated shape utility."""
    result = torch.broadcast_shapes(*shapes)  # pyright: ignore[reportUnknownMemberType, reportUnknownVariableType]
    return typing.cast(torch.Size, result)


def unit_direction(raw: torch.Tensor) -> torch.Tensor:
    """Normalize a direction, using the first basis vector if its norm is zero."""
    epsilon = torch.finfo(raw.dtype).eps
    norm = raw.norm(dim=-1, keepdim=True)
    pole = torch.zeros_like(raw)
    pole[..., 0] = 1
    return torch.where(norm > epsilon, raw / norm.clamp_min(epsilon), pole)
