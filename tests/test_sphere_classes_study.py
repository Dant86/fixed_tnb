"""End-to-end checks for the paired synthetic-class study."""

import math
import os
import subprocess
import sys
from pathlib import Path

import torch

from apps.studies.sphere_classes import VMFConfig, generate_spherical_prior_data
from apps.studies.sphere_classes.probes import ridge_probe_metrics


def test_cli_saves_aligned_posterior_samples(tmp_path: Path) -> None:
    output = tmp_path / "study.pt"
    args = [
        sys.executable,
        "-m",
        "apps.studies.sphere_classes.main",
        "--output",
        str(output),
        "--device",
        "cpu",
        "--latent-dim",
        "3",
        "--observed-dim",
        "4",
        "--imbalance",
        "4",
        "--overlap",
        "0.1",
        "--tau-ratio",
        "3",
        "--train-size",
        "35",
        "--test-size",
        "11",
        "--epochs",
        "12",
        "--batch-size",
        "8",
        "--train-draws",
        "2",
        "--posterior-draws",
        "5",
        "--eval-draws",
        "3",
        "--probe-train-size",
        "20",
        "--hidden-dim",
        "8",
    ]
    env = dict(os.environ, OMP_NUM_THREADS="1", MKL_NUM_THREADS="1")
    completed = subprocess.run(
        args, env=env, check=False, capture_output=True, text=True
    )
    assert completed.returncode == 0, completed.stderr
    result = torch.load(output, weights_only=True)
    assert result["held_out"]["observed"].shape == (11, 4)
    assert result["held_out"]["latents"].shape == (11, 3)
    assert result["held_out"]["classes"].shape == (11,)
    assert result["held_out"]["classes"].dtype == torch.long
    for key in ("gaussian", "stnb"):
        samples = result["posterior_samples"][key]
        assert samples.shape == (11, 5, 3)
        assert samples.device.type == "cpu"
        assert torch.isfinite(samples).all()
        history = result["held_out_metrics"][key]
        assert [row["epoch"] for row in history] == [10, 12]
        for row in history:
            assert all(math.isfinite(row[k]) for k in ("nll", "kl", "elbo"))
            assert math.isclose(row["elbo"], -(row["nll"] + row["kl"]))
        probes = result["probe_metrics"][key]
        assert probes["n_train"] == 20
        assert probes["n_test"] == 11
        assert math.isfinite(probes["linear_r2"])
        assert math.isfinite(probes["kernel_r2"])
    stnb = result["posterior_samples"]["stnb"]
    torch.testing.assert_close(stnb.norm(dim=-1), torch.ones_like(stnb[..., 0]))
    prior = result["mixture"]["class_prior"]
    taus = result["mixture"]["taus"]
    torch.testing.assert_close(prior.max() / prior.min(), torch.tensor(4.0))
    torch.testing.assert_close(taus.max() / taus.min(), torch.tensor(3.0))

    # In d=3, the polar cosine follows a truncated exponential on [-1, 1].
    cutoff = 0.5**0.5
    cap_spill = (torch.exp(-taus * (1 - cutoff)) - torch.exp(-2 * taus)) / (
        1 - torch.exp(-2 * taus)
    )
    torch.testing.assert_close(cap_spill.mean(), torch.tensor(0.1), atol=1e-5, rtol=0)

    mixture = result["mixture"]
    with torch.random.fork_rng():
        torch.manual_seed(result["settings"]["data_seed"])
        expected = generate_spherical_prior_data(
            VMFConfig(6, mixture["class_prior"], taus, mixture["mus"]),
            n_train_samples=35,
            n_test_samples=11,
            latent_dim=3,
            observed_dim=4,
            kappa=result["settings"]["kappa"],
        ).test
    for field in ("classes", "latents", "observed"):
        torch.testing.assert_close(result["held_out"][field], getattr(expected, field))


def test_kernel_ridge_recovers_a_nonlinear_directional_mapping() -> None:
    angles = torch.arange(128, dtype=torch.float64) * (2 * math.pi / 128)
    test_angles = angles + math.pi / 128
    train = torch.stack((angles.cos(), angles.sin()), dim=1)
    test = torch.stack((test_angles.cos(), test_angles.sin()), dim=1)
    train_targets = torch.stack(((2 * angles).cos(), (2 * angles).sin()), dim=1)
    test_targets = torch.stack(
        ((2 * test_angles).cos(), (2 * test_angles).sin()), dim=1
    )
    metrics = ridge_probe_metrics(train, train_targets, test, test_targets, ridge=0.01)

    linear, kernel = metrics["linear_r2"], metrics["kernel_r2"]
    assert linear is not None and abs(linear) < 0.01
    assert kernel is not None and kernel > 0.99
