"""Check the Gaussian controls used in the matched VAE experiment."""

import math

import pytest
import torch
from scipy.integrate import quad
from torch.nn.functional import normalize

from tnb_vae.experiments.angular_gaussian import Gaussian, RadialQuadrature
from tnb_vae.experiments.anisotropic_vae import Case, Encoder, Teacher, estimate


@pytest.mark.parametrize("dim", [2, 3, 32, 512])
def test_centered_isotropic_projects_to_uniform(dim):
    mu = torch.zeros(2, dim, dtype=torch.double)
    scale = torch.tensor([[0.19], [4.2]], dtype=mu.dtype)
    q = Gaussian(mu, scale)
    value = normalize(torch.arange(1, dim + 1, dtype=mu.dtype), dim=-1).expand(2, -1)
    area = math.log(2) + dim / 2 * math.log(math.pi) - math.lgamma(dim / 2)
    torch.testing.assert_close(
        q.angular_log_prob(value, RadialQuadrature(96, mu)),
        torch.full((2,), -area, dtype=mu.dtype),
        atol=1e-8,
        rtol=1e-8,
    )


def test_precision_gaussian_sampling_density_and_kl_match_dense_reference():
    torch.manual_seed(202)
    mu = torch.randn(2, 4, dtype=torch.double)
    scale = mu.new_tensor([[0.8], [1.3]])
    factor = torch.randn(2, 4, 2, dtype=mu.dtype)
    posterior = Gaussian(mu, scale, factor)
    precision = (torch.eye(4, dtype=mu.dtype) + factor @ factor.mT) / (
        scale.unsqueeze(-1).square()
    )
    reference = torch.distributions.MultivariateNormal(mu, precision_matrix=precision)
    prior = torch.distributions.MultivariateNormal(
        torch.zeros_like(mu), torch.eye(4, dtype=mu.dtype)
    )
    draws = posterior.rsample((24_000,))
    torch.testing.assert_close(
        posterior.log_prob(draws[:12]), reference.log_prob(draws[:12])
    )
    torch.testing.assert_close(
        posterior.kl_to_standard_normal(),
        torch.distributions.kl_divergence(reference, prior),
    )
    torch.testing.assert_close(draws.mean(0), mu, atol=0.019, rtol=0)
    centered = draws - mu
    cov = torch.einsum("sbi,sbj->bij", centered, centered) / len(draws)
    torch.testing.assert_close(cov, reference.covariance_matrix, atol=0.035, rtol=0)


def test_projected_precision_matches_independent_integral_and_has_gradients():
    mu = torch.tensor([[1.2, -0.4, 0.3]], dtype=torch.double, requires_grad=True)
    scale = torch.tensor([[0.65]], dtype=mu.dtype, requires_grad=True)
    factor = mu.new_tensor([[[1.2], [0.3], [-0.7]]], requires_grad=True)
    fixed = normalize(mu.detach(), dim=-1)
    points = torch.stack([fixed, -fixed, fixed.roll(1, -1)])
    posterior = Gaussian(mu, scale, factor)
    quadrature = RadialQuadrature(96, mu)
    angular = posterior.angular_log_prob(points, quadrature)
    for direction, exact in zip(points, angular, strict=True):
        with torch.no_grad():
            integral = quad(
                lambda r, direction=direction: (
                    posterior.log_prob(r * direction).exp().item() * r**2
                ),
                0,
                math.inf,
                epsabs=1e-13,
            )[0]
        assert exact.item() == pytest.approx(math.log(integral), abs=1e-8)
    for gradient in torch.autograd.grad(angular.sum(), (mu, scale, factor)):
        assert torch.isfinite(gradient).all() and gradient.abs().sum() > 0

    # The induced sphere density is normalized with respect to surface area.
    radians = torch.arange(1024, dtype=mu.dtype) * (2 * math.pi / 1024)
    circle = torch.stack([radians.cos(), radians.sin()], dim=-1)
    q2 = Gaussian(mu[0, :2], mu.new_tensor([0.7, 1.3]))
    mass = q2.angular_log_prob(circle, quadrature).exp().mean() * (2 * math.pi)
    torch.testing.assert_close(mass, mass.new_tensor(1.0))


def test_ambient_and_angular_elbos_agree_at_the_prior():
    dtype = torch.double
    case = Case("stiff", "rotated", 0.6)
    teacher = Teacher(4, case, 12, torch.empty((), dtype=dtype))
    x = teacher.observations(3, 13)
    base_parameters = torch.zeros(3, 8, dtype=dtype)
    quadrature = RadialQuadrature(96, x)
    results = []
    for family in ("Gaussian diagonal", "Projected diagonal"):
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(6)
            results.append(
                estimate(
                    Encoder(4, 2, family, 8),
                    teacher,
                    base_parameters,
                    x,
                    0.6,
                    48,
                    quadrature,
                )
            )
    torch.testing.assert_close(results[0].reconstruction, results[1].reconstruction)
    torch.testing.assert_close(results[0].kl, results[1].kl, atol=1e-8, rtol=0)
    torch.testing.assert_close(
        results[0].log_ratio, results[1].log_ratio, atol=1e-8, rtol=0
    )


def test_large_rotated_teacher_preserves_spectrum_and_mixes_coordinates():
    dtype = torch.double
    case = Case("stiff", "rotated", 0.6)
    teacher = Teacher(512, case, 12, torch.empty((), dtype=dtype))
    width = teacher.dim - 1
    tangent_features = torch.eye(width, dtype=dtype)[:4]
    zeros = torch.zeros(4, 1, dtype=dtype)
    features = torch.cat((zeros, tangent_features, zeros), dim=-1)
    rotated = teacher(features)[:, 1:-1] / teacher.scales
    torch.testing.assert_close(rotated @ rotated.mT, torch.eye(4, dtype=dtype))
    assert (rotated.abs() > 0.01).sum(-1).min() > width // 2
