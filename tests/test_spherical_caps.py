"""Check spherical cap sampling, normalization, and concentration gradients."""

import math

import pytest
import torch
from scipy import special

from tnb_vae.distributions import power_spherical, von_mises_fisher

type Family = (
    type[power_spherical.PowerSpherical] | type[von_mises_fisher.VonMisesFisher]
)


@pytest.mark.parametrize(
    "family", [power_spherical.PowerSpherical, von_mises_fisher.VonMisesFisher]
)
@pytest.mark.parametrize("dim", [2, 3, 16])
def test_uniform_and_batched_pathwise_gradients(
    family: Family,
    dim: int,
) -> None:
    torch.manual_seed(23)
    raw = torch.randn(2, 1, dim, dtype=torch.double, requires_grad=True)
    direction = torch.nn.functional.normalize(raw, dim=-1)
    kappa = torch.tensor([0.0, 1e-5, 2.0, 50.0], dtype=torch.double, requires_grad=True)
    posterior = family(direction, kappa)
    draws = posterior.rsample((3, 2))
    assert draws.shape == (3, 2, 2, 4, dim)
    torch.testing.assert_close(draws.norm(dim=-1), torch.ones_like(draws[..., 0]))
    log_density = posterior.log_prob(draws)
    assert torch.isfinite(log_density).all()
    area = math.log(2) + dim / 2 * math.log(math.pi) - math.lgamma(dim / 2)
    torch.testing.assert_close(
        log_density[..., 0], torch.full_like(log_density[..., 0], -area)
    )
    kl = posterior.kl_to_uniform()
    assert kl.shape == (2, 4)
    torch.testing.assert_close(kl[:, 0], torch.zeros(2, dtype=torch.double))
    assert (kl[:, 3] > kl[:, 2]).all()
    (kl.sum() + draws[..., 0].sum()).backward()
    for gradient in (raw.grad, kappa.grad):
        assert gradient is not None and torch.isfinite(gradient).all()


@pytest.mark.parametrize("dim", [3, 16])
@pytest.mark.parametrize(
    "family", [power_spherical.PowerSpherical, von_mises_fisher.VonMisesFisher]
)
def test_empirical_latitude_matches_theoretical_mean(
    dim: int,
    family: Family,
) -> None:
    torch.manual_seed(59)
    mu = torch.zeros(dim, dtype=torch.double)
    mu[0] = 1
    scale = 20.0
    posterior = family(mu, scale)
    draws = posterior.sample(torch.Size([12_000]))
    if family is power_spherical.PowerSpherical:
        expected = scale / (dim - 1 + scale)
    else:
        expected = special.ive(dim / 2, scale) / special.ive(dim / 2 - 1, scale)
    assert draws[:, 0].mean().item() == pytest.approx(expected, abs=0.01)


@pytest.mark.parametrize(
    "family", [power_spherical.PowerSpherical, von_mises_fisher.VonMisesFisher]
)
def test_kl_gradient_matches_central_difference(
    family: Family,
) -> None:
    mu = torch.eye(16, dtype=torch.double)[0]
    scale = torch.tensor(7.0, dtype=torch.double, requires_grad=True)
    (gradient,) = torch.autograd.grad(family(mu, scale).kl_to_uniform(), scale)
    upper = family(mu, 7.0001).kl_to_uniform()
    lower = family(mu, 6.9999).kl_to_uniform()
    torch.testing.assert_close(gradient, (upper - lower) / 0.0002)
