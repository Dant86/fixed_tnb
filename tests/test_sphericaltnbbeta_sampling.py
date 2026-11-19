"""Regression checks for independent batched spherical noise draws."""

import pytest
import torch
from torch.nn import functional

from tnb_vae.distributions import sphericaltnbbeta


@pytest.fixture
def mu() -> torch.Tensor:
    torch.manual_seed(310)
    return torch.tensor([0.0, 0.0, 1.0], dtype=torch.float64)


@pytest.mark.parametrize("shape", [(), (7,), (2, 4), [2, 4]])
def test_single_distribution_sample_shapes(
    mu: torch.Tensor, shape: tuple[int, ...] | list[int]
) -> None:
    dist = sphericaltnbbeta.SphericalTNBBeta(0.7, 0.4, mu)
    value = dist.rsample(shape)
    assert value.shape == torch.Size(shape) + (3,)
    assert value.dtype == torch.float64
    torch.testing.assert_close(
        value.norm(dim=-1), torch.ones(value.shape[:-1], dtype=value.dtype)
    )


def test_independent_batched_noise(mu: torch.Tensor) -> None:
    mu = mu.expand(3, 3)
    dist = sphericaltnbbeta.SphericalTNBBeta(
        torch.full((3,), 0.7), torch.full((3,), 0.4), mu
    )
    value = dist.rsample((7,))
    assert value.shape == (7, 3, 3)
    latitude = (value * mu).sum(-1)
    tangent = functional.normalize(value[..., :2], dim=-1)
    assert not torch.allclose(latitude[:, 0], latitude[:, 1])
    assert not torch.allclose(tangent[:, 0], tangent[:, 1])


def test_broadcast_parameter_batches(mu: torch.Tensor) -> None:
    mu = mu.expand(2, 3, 3)
    p = torch.tensor([[0.3], [0.7]], dtype=torch.float64)
    q = torch.tensor([0.1, 0.3, 0.5], dtype=torch.float64)
    dist = sphericaltnbbeta.SphericalTNBBeta(p, q, mu)
    value = dist.rsample((4, 5))
    assert dist.batch_shape == (2, 3)
    assert dist.event_shape == (3,)
    assert value.shape == (4, 5, 2, 3, 3)
    assert dist.log_prob(value).shape == (4, 5, 2, 3)


def test_mixed_axes_and_no_sample_dimensions() -> None:
    mu = torch.tensor(
        [[1.0, 0.0, 0.0], [-1.0, 0.0, 0.0], [0.0, 0.0, 1.0]], dtype=torch.float64
    )
    value = sphericaltnbbeta.SphericalTNBBeta(0.7, 0.4, mu).rsample()
    assert value.shape == (3, 3)
    assert torch.isfinite(value).all()
    torch.testing.assert_close(value.norm(dim=-1), torch.ones(3, dtype=value.dtype))


def test_batched_pathwise_gradients() -> None:
    p = torch.tensor([0.3, 0.6, 0.8], dtype=torch.float64, requires_grad=True)
    q = torch.tensor([0.1, 0.4, 0.6], dtype=torch.float64, requires_grad=True)
    raw = torch.tensor(
        [[0.2, 0.3, 0.9], [-0.4, 0.2, 0.8], [0.8, -0.3, 0.4]],
        dtype=torch.float64,
        requires_grad=True,
    )
    mu = functional.normalize(raw, dim=-1)
    value = sphericaltnbbeta.SphericalTNBBeta(p, q, mu).rsample((7,))
    loss = (value * torch.tensor([0.3, -0.7, 1.0], dtype=value.dtype)).sum()
    grads = torch.autograd.grad(loss, (p, q, raw))
    for grad in grads:
        assert torch.isfinite(grad).all()
        assert grad.abs().sum().item() > 0


def test_sampling_median(mu: torch.Tensor) -> None:
    p = torch.tensor([0.25, 0.75], dtype=torch.float64)
    mu = mu.expand(2, 3)
    value = sphericaltnbbeta.SphericalTNBBeta(p, 0.4, mu).rsample((10000,))
    y = ((value * mu).sum(-1) + 1) / 2
    torch.testing.assert_close(y.median(dim=0).values, p, atol=0.02, rtol=0)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA unavailable")
def test_cuda_draws(mu: torch.Tensor) -> None:
    mu = mu.float().cuda().expand(3, 3)
    value = sphericaltnbbeta.SphericalTNBBeta(0.7, 0.4, mu).rsample((7,))
    assert value.device == mu.device
    assert value.dtype == mu.dtype
    assert value.shape == (7, 3, 3)
