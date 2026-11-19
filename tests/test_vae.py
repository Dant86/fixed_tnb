"""Tests for VAE composition and portable model checkpoints."""

import dataclasses
import json
import pathlib

import pytest
import torch

from tnb_vae import presets, serialization, vae
from tnb_vae.data import mnist
from tnb_vae.models.backbones import shallow_mlp
from tnb_vae.models.prob_models import bernoulli, spherical_tnbbeta
from tnb_vae.serialization import config_codec


@pytest.fixture
def config(tmp_path: pathlib.Path) -> vae.VAEConfig:
    return vae.VAEConfig(
        posterior=spherical_tnbbeta.SphericalTNBBetaDescriptor(
            shallow_mlp.ShallowMLPDescriptor(5, 8), 3
        ),
        likelihood=bernoulli.BernoulliDescriptor(
            shallow_mlp.ShallowMLPDescriptor(3, 8), 5
        ),
        dataset=mnist.MNISTDescriptor(tmp_path / "nonexistent"),
    )


def test_vae_registers_modules_and_preserves_shapes(config: vae.VAEConfig) -> None:
    model = vae.VAE(config)
    assert model.config == config
    assert {key.split(".")[0] for key in model.state_dict()} == {
        "posterior",
        "likelihood",
    }
    inputs = torch.randn(4, 5)
    posterior = model.encode(inputs)
    assert posterior.batch_shape == (4,)
    latent = posterior.rsample((2,))
    assert model.decode(latent).batch_shape == (2, 4, 5)
    reconstruction = model.forward(inputs, sample_shape=(2,))
    loss = -reconstruction.log_prob(torch.zeros(4, 5)).sum()
    loss.backward()
    assert all(parameter.grad is not None for parameter in model.parameters())


def test_config_codec_round_trip(config: vae.VAEConfig) -> None:
    encoded = config_codec.encode_config(config)
    assert config_codec.decode_config(json.loads(json.dumps(encoded))) == config
    preset = presets.CONFIG_REGISTRY["mnist_vae"]
    assert config_codec.decode_config(config_codec.encode_config(preset)) == preset


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_checkpoint_round_trip(
    config: vae.VAEConfig, tmp_path: pathlib.Path, dtype: torch.dtype
) -> None:
    model = vae.VAE(config).to(dtype=dtype)
    path = tmp_path / "nested" / "checkpoint"
    serialization.save_checkpoint(model, path)
    restored = serialization.load_checkpoint(path)
    assert restored.config == config
    assert restored.training
    for name, value in model.state_dict().items():
        actual = restored.state_dict()[name]
        assert actual.device.type == "cpu"
        assert actual.dtype == value.dtype
        torch.testing.assert_close(actual, value, rtol=0, atol=0)
    latent = torch.randn(4, 3, dtype=dtype)
    target = torch.zeros(4, 5, dtype=dtype)
    torch.testing.assert_close(
        model.decode(latent).log_prob(target), restored.decode(latent).log_prob(target)
    )
    inputs = torch.randn(4, 5, dtype=dtype)
    direction = torch.nn.functional.normalize(torch.randn(4, 3, dtype=dtype), dim=-1)
    torch.testing.assert_close(
        model.encode(inputs).log_prob(direction),
        restored.encode(inputs).log_prob(direction),
    )


def test_existing_checkpoint_is_untouched(
    config: vae.VAEConfig, tmp_path: pathlib.Path
) -> None:
    path = tmp_path / "checkpoint"
    path.mkdir()
    sentinel = path / "sentinel"
    sentinel.write_text("keep")
    with pytest.raises(FileExistsError):
        serialization.save_checkpoint(vae.VAE(config), path)
    assert sentinel.read_text() == "keep"
    assert list(path.iterdir()) == [sentinel]


def test_incomplete_checkpoint_fails(tmp_path: pathlib.Path) -> None:
    with pytest.raises(FileNotFoundError, match="config.json"):
        serialization.load_checkpoint(tmp_path)


@pytest.mark.parametrize("kind", ["version", "tag", "dimension", "unknown_field"])
def test_malformed_metadata_fails(
    config: vae.VAEConfig, tmp_path: pathlib.Path, kind: str
) -> None:
    path = tmp_path / "checkpoint"
    serialization.save_checkpoint(vae.VAE(config), path)
    metadata_path = path / "config.json"
    metadata = json.loads(metadata_path.read_text())
    if kind == "version":
        metadata["format_version"] = 999
    elif kind == "tag":
        metadata["config"]["posterior"]["type"] = "unknown"
    elif kind == "dimension":
        metadata["config"]["posterior"]["output_dim"] = True
    else:
        metadata["config"]["extra"] = 3
    metadata_path.write_text(json.dumps(metadata))
    with pytest.raises(ValueError):
        serialization.load_checkpoint(path)


def test_mismatched_weights_fail(config: vae.VAEConfig, tmp_path: pathlib.Path) -> None:
    path = tmp_path / "checkpoint"
    serialization.save_checkpoint(vae.VAE(config), path)
    torch.save({}, path / "weights.pt")
    with pytest.raises(RuntimeError, match="Missing key"):
        serialization.load_checkpoint(path)


def test_failed_save_does_not_publish(
    config: vae.VAEConfig, tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def fail_save(*args: object, **kwargs: object) -> None:
        raise OSError("simulated disk error")

    monkeypatch.setattr(torch, "save", fail_save)
    path = tmp_path / "checkpoint"
    with pytest.raises(OSError, match="disk error"):
        serialization.save_checkpoint(vae.VAE(config), path)
    assert not path.exists()
    assert list(tmp_path.iterdir()) == []


def test_vae_rejects_incompatible_latent_dimensions(config: vae.VAEConfig) -> None:
    bad = dataclasses.replace(
        config,
        likelihood=bernoulli.BernoulliDescriptor(
            shallow_mlp.ShallowMLPDescriptor(4, 8), 5
        ),
    )
    with pytest.raises(ValueError, match="latent"):
        vae.VAE(bad)


def test_load_does_not_consult_presets(
    config: vae.VAEConfig, tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    path = tmp_path / "checkpoint"
    serialization.save_checkpoint(vae.VAE(config), path)
    monkeypatch.delattr(presets, "CONFIG_REGISTRY")
    assert serialization.load_checkpoint(path).config == config


def test_missing_weights_fail(config: vae.VAEConfig, tmp_path: pathlib.Path) -> None:
    path = tmp_path / "checkpoint"
    serialization.save_checkpoint(vae.VAE(config), path)
    (path / "weights.pt").unlink()
    with pytest.raises(FileNotFoundError, match="weights.pt"):
        serialization.load_checkpoint(path)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA unavailable")
def test_checkpoint_device_mapping(
    config: vae.VAEConfig, tmp_path: pathlib.Path
) -> None:
    path = tmp_path / "checkpoint"
    serialization.save_checkpoint(vae.VAE(config).cuda(), path)
    assert all(
        p.device.type == "cpu" for p in serialization.load_checkpoint(path).parameters()
    )
    restored = serialization.load_checkpoint(path, device=torch.device("cuda"))
    assert all(p.device.type == "cuda" for p in restored.parameters())
