"""Check the transformed ACG against quadrature and dense references."""

import math
from typing import TypedDict

import pytest
import torch
from scipy.special import roots_legendre
from torch.nn.functional import normalize

from tnb_vae.core.math_ops import apply_householder_frame
from tnb_vae.distributions import (
    AnisotropicSphericalTNBBeta,
    SphericalTNBBeta,
    diagonal_gaussian,
    isotropic_gaussian,
    low_rank_gaussian,
)


class ShapeArgs(TypedDict, total=False):
    diagonal: torch.Tensor
    low_rank: torch.Tensor


def shape_args(structure: str, value: torch.Tensor) -> ShapeArgs:
    if structure == "diagonal":
        return {"diagonal": value}
    return {"low_rank": value}


def sphere_grid():
    heights, weights = roots_legendre(96)
    height = torch.from_numpy(heights)[:, None]
    angle = torch.arange(128, dtype=height.dtype) * (2 * math.pi / 128)
    radius = (1 - height.square()).sqrt()
    points = torch.stack(
        [height.expand(-1, 128), radius * angle.cos(), radius * angle.sin()], -1
    )
    return points, torch.from_numpy(weights)[:, None] * (2 * math.pi / 128)


@pytest.mark.parametrize("structure", ["diagonal", "low_rank"])
def test_isotropic_reduction(structure):
    mu = normalize(torch.tensor([[1.0, -2.0, 3.0], [-1.0, 2.0, 3.0]]), dim=-1)
    p = torch.tensor([0.73, 0.33])
    q = torch.tensor([0.0, 0.72])
    shape = (2,) if structure == "diagonal" else (2, 2)
    zero = torch.zeros(shape)
    posterior = AnisotropicSphericalTNBBeta(p, q, mu, **shape_args(structure, zero))
    reference = SphericalTNBBeta(p, q, mu)
    points = torch.cat([posterior.rsample((128,)), mu[None], -mu[None]])
    torch.testing.assert_close(
        posterior.log_prob(points), reference.log_prob(points), atol=5e-6, rtol=5e-6
    )
    torch.testing.assert_close(points.norm(dim=-1), torch.ones_like(points[..., 0]))


@pytest.mark.parametrize("structure", ["diagonal", "low_rank"])
def test_normalization_and_moments_with_negative_conditional_q(structure):
    torch.manual_seed(320)
    points, weights = sphere_grid()
    mu = points.new_tensor([1.0, 0.0, 0.0])
    shape = (
        points.new_tensor([1.2, -1.2])
        if structure == "diagonal"
        else points.new_tensor([[3.0], [0.7]])
    )
    p, q = 0.71, 0.15
    posterior = AnisotropicSphericalTNBBeta(p, q, mu, **shape_args(structure, shape))
    # The largest determinant-normalized tangent precision eigenvalue exceeds
    # 1/(1-q) in both cases, so some directions have q(v) < 0.
    mass = posterior.log_prob(points).exp() * weights
    torch.testing.assert_close(mass.sum(), points.new_tensor(1.0), atol=2e-7, rtol=0)
    draws = posterior.rsample((40_000,))
    torch.testing.assert_close(draws.norm(dim=-1), torch.ones_like(draws[..., 0]))
    torch.testing.assert_close(
        draws.median(dim=0).values[0], points.new_tensor(2 * p - 1), atol=0.012, rtol=0
    )
    expected = torch.einsum("ij,ija,ijb->ab", mass, points, points)
    torch.testing.assert_close(
        draws.mT @ draws / len(draws), expected, atol=0.009, rtol=0
    )


def test_low_rank_density_against_inverse_odds_and_dense_acg():
    torch.manual_seed(81)
    mu = normalize(torch.randn(5, dtype=torch.double), dim=-1)
    factor = torch.randn(4, 2, dtype=mu.dtype)
    p, q = 0.27, 0.61
    posterior = AnisotropicSphericalTNBBeta(p, q, mu, low_rank=factor)
    precision = torch.eye(4, dtype=mu.dtype) + factor @ factor.mT
    precision = precision * torch.linalg.det(precision).pow(-1 / 4)
    points = normalize(torch.randn(127, 5, dtype=mu.dtype), dim=-1)
    h, *tangent = apply_householder_frame(mu, points).unbind(-1)
    u = (1 + h) / 2
    u0 = (1 - p) * u / (p * (1 - u) + (1 - p) * u)
    h0 = 2 * u0 - 1
    rho_ratio = ((1 - h0.square()) / (1 - h.square())).sqrt()
    y0 = torch.stack(tangent, dim=-1) * rho_ratio[..., None]
    quad = h0.square() / (1 - q) + torch.einsum("...i,ij,...j->...", y0, precision, y0)
    area = 2 * math.pi**2.5 / math.gamma(2.5)
    du0_du = p * (1 - p) / (p * (1 - u) + (1 - p) * u).square()
    reference = -math.log(area * math.sqrt(1 - q)) - 2.5 * quad.log()
    reference += du0_du.log() + 2 * rho_ratio.log()
    torch.testing.assert_close(posterior.log_prob(points), reference)


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
@pytest.mark.parametrize("structure", ["diagonal", "low_rank"])
def test_batched_gradients_and_poles(dtype, structure):
    torch.manual_seed(5)
    raw = torch.randn(2, 1, 4, dtype=dtype, requires_grad=True)
    p = torch.tensor([1e-6, 0.56, 1 - 1e-6], dtype=dtype, requires_grad=True)
    q = torch.tensor(1 - 1e-6, dtype=dtype, requires_grad=True)
    shape = (2, 1, 3) if structure == "diagonal" else (2, 1, 3, 2)
    param = torch.zeros(shape, dtype=dtype, requires_grad=True)
    mu = normalize(raw, dim=-1)
    posterior = AnisotropicSphericalTNBBeta(p, q, mu, **shape_args(structure, param))
    points = posterior.rsample((5, 4))
    assert points.shape == (5, 4, 2, 3, 4)
    assert points.dtype == dtype and points.device == mu.device
    poles = torch.stack([mu, -mu]).expand(2, 2, 3, 4)
    density = posterior.log_prob(poles)
    one_minus_r = 2 * (1 - p)
    one_plus_r = 2 * p
    # Analytic pole density equals ACG pole density times the surface Jacobian.
    acg_pole = 1.5 * torch.log1p(-q) - math.log(2 * math.pi**2)
    expected = acg_pole + 1.5 * torch.stack(
        [(one_plus_r / one_minus_r).log(), (one_minus_r / one_plus_r).log()]
    )
    torch.testing.assert_close(density, expected[:, None, :].expand_as(density))
    near_poles = normalize(poles + 1e-5 * torch.randn_like(poles), dim=-1)
    loss = (
        points[..., 1].mean()
        + posterior.log_prob(points).mean()
        + density.mean()
        + posterior.log_prob(near_poles).mean()
    )
    for gradient in torch.autograd.grad(loss, (raw, p, q, param)):
        assert torch.isfinite(gradient).all()


def test_circle_and_parameter_constraints():
    mu = torch.tensor([0.6, 0.8], dtype=torch.float64)
    angles = torch.arange(8192, dtype=mu.dtype) * (2 * math.pi / 8192)
    points = torch.stack([angles.cos(), angles.sin()], dim=-1)
    posterior = AnisotropicSphericalTNBBeta(
        0.82, 0.55, mu, low_rank=mu.new_tensor([[3]])
    )
    torch.testing.assert_close(
        posterior.log_prob(points).exp().mean() * (2 * math.pi), mu.new_tensor(1.0)
    )
    for p, q in [(0, 0), (1, 0), (0.5, -0.01), (0.5, 1)]:
        with pytest.raises(ValueError):
            AnisotropicSphericalTNBBeta(p, q, mu, diagonal=mu.new_zeros(1))
    with pytest.raises(ValueError):
        AnisotropicSphericalTNBBeta(0.5, 0, mu, diagonal=mu.new_zeros(2))


def test_gaussians_against_dense_covariance():
    torch.manual_seed(65)
    loc = torch.randn(2, 1, 5, dtype=torch.double)
    scale = torch.tensor([1.0, 1.3, 0.65], dtype=loc.dtype)
    factor = torch.randn(5, 2, dtype=loc.dtype, requires_grad=True)
    diag_scale = scale[:, None] * torch.linspace(0.7, 1.1, 5, dtype=loc.dtype)
    value = torch.randn(13, 2, 3, 5, dtype=loc.dtype)
    isotropic = isotropic_gaussian(loc, scale)
    diagonal = diagonal_gaussian(loc, diag_scale)
    low_rank = low_rank_gaussian(loc, diag_scale, factor)
    cov_diag = torch.diag_embed(diag_scale.square())
    dense = torch.distributions.MultivariateNormal
    for family, cov in [
        (isotropic, torch.eye(5, dtype=loc.dtype) * scale[:, None, None].square()),
        (diagonal, cov_diag),
        (low_rank, cov_diag + factor @ factor.mT),
    ]:
        reference = dense(loc, covariance_matrix=cov)
        assert family.rsample((13,)).shape == value.shape
        torch.testing.assert_close(family.log_prob(value), reference.log_prob(value))
    draws = low_rank.rsample((16_000,))[:, 0, 0] - loc[0, 0]
    torch.testing.assert_close(
        draws.mT @ draws / len(draws),
        cov_diag[0] + factor @ factor.mT,
        atol=0.13,
        rtol=0,
    )
    (low_rank.log_prob(value).mean() + draws.mean()).backward()
    assert factor.grad is not None and torch.isfinite(factor.grad).all()


def test_low_rank_pathwise_gradients_against_finite_differences():
    mu = normalize(torch.tensor([0.8, -0.3, 0.1, 0.5], dtype=torch.float64), dim=-1)
    p = mu.new_tensor(0.62, requires_grad=True)
    q = mu.new_tensor(0.23, requires_grad=True)
    factor = mu.new_tensor([[0.8, -0.1], [0.5, 0.2], [-0.1, 0.3]], requires_grad=True)

    def objective(p, q, factor):
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(7)
            posterior = AnisotropicSphericalTNBBeta(p, q, mu, low_rank=factor)
            points = posterior.rsample((9,))
            return points[..., 1].square().mean() + posterior.log_prob(points).mean()

    assert torch.autograd.gradcheck(objective, (p, q, factor))


def test_expand_adds_broadcast_batches():
    mu = torch.tensor([1.0, 0.0, 0.0])
    posterior = AnisotropicSphericalTNBBeta(0.6, 0.2, mu, low_rank=mu.new_ones(2, 1))
    expanded = posterior.expand(torch.Size((2, 3)))
    points = expanded.rsample((4,))
    assert points.shape == (4, 2, 3, 3)
    torch.testing.assert_close(expanded.log_prob(points), posterior.log_prob(points))


def test_low_rank_scores_higher_precision_values():
    mu = torch.tensor([1.0, 0.0, 0.0], dtype=torch.float32)
    factor = mu.new_tensor([[2.0], [-0.5]])
    posterior = AnisotropicSphericalTNBBeta(0.6, 0.2, mu, low_rank=factor)
    reference = AnisotropicSphericalTNBBeta(
        posterior.p.double(),
        posterior.q.double(),
        mu.double(),
        low_rank=factor.double(),
    )
    points = normalize(posterior.rsample((17,)).double(), dim=-1)
    torch.testing.assert_close(
        posterior.log_prob(points), reference.log_prob(points), atol=5e-7, rtol=5e-7
    )
