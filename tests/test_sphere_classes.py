import pytest
import torch

from apps.studies import sphere_classes
from apps.studies.sphere_classes import dataset


def test_vmf_labels_follow_weights_and_select_their_mean_direction() -> None:
    mus = torch.eye(3, dtype=torch.float64)
    config = sphere_classes.VMFConfig(
        3, torch.tensor([0.2, 0.0, 0.8]), torch.full((3,), 40.0), 2 * mus
    )

    with torch.random.fork_rng():
        torch.manual_seed(42)
        latents, labels = dataset.assemble_latents(3, 2048, config)

    assert latents.shape == (2048, 3)
    assert labels.shape == (2048,)
    assert labels.dtype == torch.long
    assert latents.dtype == mus.dtype
    frequencies = torch.bincount(labels, minlength=3).double() / len(labels)
    torch.testing.assert_close(
        frequencies, torch.tensor([0.2, 0.0, 0.8], dtype=mus.dtype), atol=0.04, rtol=0
    )
    torch.testing.assert_close(latents.norm(dim=-1), torch.ones_like(latents[:, 0]))
    assert (latents * mus[labels]).sum(-1).mean() > 0.96


def test_factory_rejects_unregistered_config_types() -> None:
    config = dataset.ClassCfg(n_classes=2)
    with pytest.raises(TypeError, match="ClassCfg"):
        dataset.assemble_latents(3, 4, config)


@pytest.mark.parametrize("observed_dim", [2, 5])
def test_generator_accepts_rectangular_maps(
    observed_dim: int,
) -> None:
    data = sphere_classes.generate_spherical_prior_data(
        dataset.VMFConfig(
            2,
            torch.tensor([0.0, 1.0]),
            torch.ones(2),
            torch.eye(3, dtype=torch.float64)[:2],
        ),
        n_train_samples=7,
        n_test_samples=4,
        latent_dim=3,
        observed_dim=observed_dim,
        kappa=4.0,
    )
    for split, count in ((data.train, 7), (data.test, 4)):
        assert split.observed.shape == (count, observed_dim)
        assert split.observed.dtype == torch.float64
        assert split.latents.shape == (count, 3)
        torch.testing.assert_close(
            split.latents.norm(dim=-1), split.latents.new_ones(count)
        )
        torch.testing.assert_close(split.classes, torch.ones(count, dtype=torch.long))

    projection = dataset.assemble_latent_projection(3, observed_dim, kappa=4.0)
    assert projection.shape == (observed_dim, 3)
    singular_values = torch.linalg.svdvals(projection)
    torch.testing.assert_close(
        singular_values[0] / singular_values[-1], torch.tensor(4.0)
    )
    torch.testing.assert_close(projection.square().sum(), torch.tensor(3.0))


@pytest.mark.parametrize(
    ("weights", "taus", "mus", "field"),
    [
        (torch.zeros(2), torch.ones(2), torch.eye(2), "class_prior"),
        (torch.ones(2), torch.tensor([1.0, -1.0]), torch.eye(2), "taus"),
        (torch.ones(2), torch.ones(2), torch.zeros(2, 2), "mus"),
    ],
)
def test_factory_rejects_invalid_mixture_parameters(weights, taus, mus, field) -> None:
    config = dataset.VMFConfig(2, weights, taus, mus)
    with pytest.raises(ValueError, match=field):
        dataset.assemble_latents(2, 4, config)


def test_split_keeps_latent_rows_aligned_and_noise_independent() -> None:
    config = dataset.VMFConfig(3, torch.ones(3), torch.full((3,), 40.0), torch.eye(3))
    with torch.random.fork_rng():
        torch.manual_seed(19)
        projection = dataset.assemble_latent_projection(3, 3)
        latents, classes = dataset.assemble_latents(3, 4096, config)
        torch.manual_seed(19)
        data = sphere_classes.generate_spherical_prior_data(
            config, n_train_samples=3072, n_test_samples=1024
        )

    torch.testing.assert_close(
        torch.cat((data.train.latents, data.test.latents)), latents
    )
    torch.testing.assert_close(
        torch.cat((data.train.classes, data.test.classes)), classes
    )
    observed = torch.cat((data.train.observed, data.test.observed))
    noise = observed - latents @ projection.mT
    covariance = noise.T.cov()
    torch.testing.assert_close(
        covariance, torch.eye(3, dtype=observed.dtype) / 3, atol=0.03, rtol=0
    )
