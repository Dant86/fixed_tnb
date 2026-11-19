"""Behavioral tests for descriptor construction and registered parameters."""

import dataclasses

import pytest
import torch

from tnb_vae import presets, vae
from tnb_vae.models import factory
from tnb_vae.models.backbones import shallow_mlp
from tnb_vae.models.prob_models import bernoulli, spherical_tnbbeta
from tnb_vae.utils import registration


def test_factory_builds_independent_trainable_models() -> None:
    descriptor = bernoulli.BernoulliDescriptor(
        backbone=shallow_mlp.ShallowMLPDescriptor(3, 8), output_dim=5
    )
    model = factory.build_prob_model(descriptor)
    other = factory.build_prob_model(descriptor)
    assert isinstance(model, torch.nn.Module)
    assert set(model.state_dict()) == set(other.state_dict())
    assert len(list(model.parameters())) == 6
    for left, right in zip(model.parameters(), other.parameters(), strict=True):
        assert left.data_ptr() != right.data_ptr()
    dist = model.distribution(torch.randn(4, 3))
    assert dist.batch_shape == (4, 5)
    loss = -dist.log_prob(torch.zeros(4, 5)).sum()
    loss.backward()
    assert all(p.grad is not None for p in model.parameters())


def test_spherical_model_has_valid_parameters_and_batch_shape() -> None:
    descriptor = spherical_tnbbeta.SphericalTNBBetaDescriptor(
        backbone=shallow_mlp.ShallowMLPDescriptor(5, 8), output_dim=3
    )
    model = factory.build_prob_model(descriptor)
    dist = model.distribution(torch.randn(2, 4, 5))
    assert dist.batch_shape == (2, 4)
    assert dist.event_shape == (3,)
    sample = dist.rsample()
    assert sample.shape == (2, 4, 3)
    assert dist.log_prob(sample).shape == (2, 4)
    torch.testing.assert_close(sample.norm(dim=-1), torch.ones(2, 4))
    sample.sum().backward()
    assert all(p.grad is not None for p in model.parameters())
    model.double()
    assert all(p.dtype == torch.float64 for p in model.parameters())


def test_descriptors_are_frozen_and_reject_invalid_dimensions() -> None:
    descriptor = shallow_mlp.ShallowMLPDescriptor(3, 8)
    with pytest.raises(dataclasses.FrozenInstanceError):
        descriptor.input_dim = 4  # pyright: ignore[reportAttributeAccessIssue]
    with pytest.raises(ValueError):
        shallow_mlp.ShallowMLPDescriptor(0, 8)
    with pytest.raises(ValueError):
        spherical_tnbbeta.SphericalTNBBetaDescriptor(descriptor, 1)
    with pytest.raises(ValueError):
        bernoulli.BernoulliDescriptor(descriptor, 0)


def test_registry_stores_config_instances_and_rejects_duplicates() -> None:
    registry: registration.Registry[vae.VAEConfig] = registration.Registry()
    preset = presets.CONFIG_REGISTRY["mnist_vae"]
    registry.register("example", preset)
    assert registry["example"] is preset
    with pytest.raises(KeyError):
        registry.register("example", preset)
    with pytest.raises(KeyError):
        registry["absent"]


def test_spherical_zero_direction_and_saturated_heads_are_valid() -> None:
    model = spherical_tnbbeta.SphericalTNBBetaModel(
        spherical_tnbbeta.SphericalTNBBetaDescriptor(
            shallow_mlp.ShallowMLPDescriptor(5, 8), 3
        )
    )
    with torch.no_grad():
        for parameter in model.parameters():
            parameter.zero_()
        model.p.bias.fill_(1000)
        model.q.bias.fill_(1000)
    dist = model.distribution(torch.zeros(4, 5))
    sample = dist.rsample()
    assert sample.shape == (4, 3)
    assert torch.isfinite(sample).all()
    torch.testing.assert_close(sample.norm(dim=-1), torch.ones(4))


def test_model_checkpoint_round_trip() -> None:
    descriptor = bernoulli.BernoulliDescriptor(
        shallow_mlp.ShallowMLPDescriptor(3, 8), 5
    )
    original = bernoulli.BernoulliModel(descriptor)
    restored = bernoulli.BernoulliModel(descriptor)
    restored.load_state_dict(original.state_dict())
    inputs = torch.randn(4, 3)
    torch.testing.assert_close(
        original.distribution(inputs).logits, restored.distribution(inputs).logits
    )
