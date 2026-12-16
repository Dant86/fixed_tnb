"""End-to-end checks for the paired synthetic-class study."""

import os
import subprocess
import sys
from pathlib import Path

import torch

from apps.studies.sphere_classes import VMFConfig, generate_spherical_prior_data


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
        "2",
        "--batch-size",
        "8",
        "--train-draws",
        "2",
        "--posterior-draws",
        "5",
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
