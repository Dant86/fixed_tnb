import pathlib

import pytest
import torch
from torch import distributions

from apps.training.train_main import compute_metrics
from tnb_vae import presets, serialization, vae
from tnb_vae.distributions import AnisotropicSphericalTNBBeta
from tnb_vae.distributions._spherical import log_surface_area
from tnb_vae.models.backbones import shallow_mlp
from tnb_vae.models.prob_models import anisotropic_gaussian, anisotropic_stnb


@pytest.mark.parametrize("family", ["gaussian", "stnb"])
@pytest.mark.parametrize("structure", ["diagonal", "low_rank"])
def test_anisotropic_preset_trains_and_round_trips(
    family: str, structure: str, tmp_path: pathlib.Path
) -> None:
    config = presets.CONFIG_REGISTRY[f"mnist_vae_anisotropic_{family}_{structure}"]
    torch.manual_seed(7)
    model = vae.VAE(config).double()
    optimizer = torch.optim.AdamW(model.parameters())
    inputs = (torch.rand(2, 4, 784) > 0.5).double()

    posterior = model.encode(inputs)
    torch.manual_seed(17)
    draws = posterior.rsample((3,))
    assert posterior.batch_shape == (2, 4)
    assert posterior.event_shape == (3,)
    assert draws.shape == (3, 2, 4, 3)
    assert torch.isfinite(posterior.log_prob(draws)).all()
    if family == "stnb":
        assert isinstance(posterior, AnisotropicSphericalTNBBeta)
        torch.testing.assert_close(draws.norm(dim=-1), torch.ones_like(draws[..., 0]))
        expected_kl = posterior.log_prob(draws).mean() + log_surface_area(3)
    elif structure == "diagonal":
        assert isinstance(posterior, distributions.Independent)
        assert isinstance(posterior.base_dist, distributions.Normal)
        assert (posterior.base_dist.scale > 0).all()
        prior = distributions.Independent(
            distributions.Normal(torch.zeros_like(draws[0]), 1), 1
        )
        expected_kl = distributions.kl_divergence(posterior, prior).mean()
    else:
        assert isinstance(posterior, distributions.LowRankMultivariateNormal)
        assert posterior.cov_factor.shape[-2:] == (3, 1)
        assert (posterior.cov_diag > 0).all()
        prior = distributions.MultivariateNormal(
            draws.new_zeros(3), torch.eye(3, dtype=draws.dtype)
        )
        expected_kl = distributions.kl_divergence(posterior, prior).mean()

    # Replay the draw used to compute the expected spherical KL.
    torch.manual_seed(17)
    metrics = compute_metrics(model, inputs, num_samples=3)
    torch.testing.assert_close(metrics.kl, expected_kl)
    (-metrics.elbo).backward()
    assert all(
        p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters()
    )
    optimizer.step()

    path = tmp_path / "checkpoint"
    serialization.save_checkpoint(model, path)
    restored = serialization.load_checkpoint(path)
    assert restored.config == config
    torch.testing.assert_close(
        restored.encode(inputs).log_prob(draws), model.encode(inputs).log_prob(draws)
    )


@pytest.mark.parametrize("rank", [0, -1, True, 4, 1.5])
def test_anisotropic_descriptors_reject_invalid_ranks(rank: int) -> None:
    backbone = shallow_mlp.ShallowMLPDescriptor(5, 8)
    with pytest.raises(ValueError, match="rank"):
        anisotropic_gaussian.AnisotropicGaussianDescriptor(backbone, 3, rank=rank)
    with pytest.raises(ValueError, match="rank"):
        anisotropic_stnb.AnisotropicSphericalTNBBetaDescriptor(backbone, 3, rank=rank)
