"""Training/evaluation isolation and JSONL metrics regression tests."""

import io
import json
import pathlib

import pytest
import torch
from torch.utils import data

from apps.training import train_main
from tnb_vae import vae
from tnb_vae.data import mnist
from tnb_vae.models.backbones import shallow_mlp
from tnb_vae.models.prob_models import bernoulli, spherical_tnbbeta


@pytest.fixture
def model(tmp_path: pathlib.Path) -> vae.VAE:
    return vae.VAE(
        vae.VAEConfig(
            spherical_tnbbeta.SphericalTNBBetaDescriptor(
                shallow_mlp.ShallowMLPDescriptor(5, 8), 3
            ),
            bernoulli.BernoulliDescriptor(shallow_mlp.ShallowMLPDescriptor(3, 8), 5),
            mnist.MNISTDescriptor(tmp_path),
        )
    )


@pytest.fixture
def loader() -> data.DataLoader[tuple[torch.Tensor, ...]]:
    return data.DataLoader(
        data.TensorDataset(torch.zeros(5, 5), torch.zeros(5)), batch_size=3
    )


def test_evaluation_disables_gradients_and_preserves_parameters_and_mode(
    model: vae.VAE,
    loader: data.DataLoader[tuple[torch.Tensor, ...]],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    for parameter in model.parameters():
        parameter.grad = torch.ones_like(parameter)
    before = {key: value.clone() for key, value in model.state_dict().items()}
    original = train_main.compute_metrics

    def inspect(
        model: vae.VAE, inputs: torch.Tensor, num_samples: int
    ) -> train_main.BatchMetrics:
        assert not torch.is_grad_enabled()
        assert not model.training
        result = original(model, inputs, num_samples)
        assert not result.kl.requires_grad
        assert not result.ll.requires_grad
        return result

    monkeypatch.setattr(train_main, "compute_metrics", inspect)
    metrics = train_main.evaluate(model, loader, num_samples=1)
    assert metrics.num_examples == 5
    assert model.training
    for key, value in model.state_dict().items():
        torch.testing.assert_close(value, before[key])
    assert all(
        p.grad is not None and torch.equal(p.grad, torch.ones_like(p))
        for p in model.parameters()
    )
    model.eval()
    train_main.evaluate(model, loader, num_samples=1)
    assert not model.training


def test_evaluation_weights_examples_not_batches(
    model: vae.VAE,
    loader: data.DataLoader[tuple[torch.Tensor, ...]],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def metrics(
        model: vae.VAE, inputs: torch.Tensor, num_samples: int
    ) -> train_main.BatchMetrics:
        count = inputs.shape[0]
        return train_main.BatchMetrics(
            torch.tensor(float(count)), torch.tensor(-2.0 * count)
        )

    monkeypatch.setattr(train_main, "compute_metrics", metrics)
    result = train_main.evaluate(model, loader, num_samples=1)
    assert result.kl == pytest.approx(2.6)
    assert result.ll == pytest.approx(-5.2)
    assert result.elbo == pytest.approx(-7.8)


def test_training_updates_parameters_and_writes_step_metrics(
    model: vae.VAE, loader: data.DataLoader[tuple[torch.Tensor, ...]]
) -> None:
    model.eval()
    before = [p.detach().clone() for p in model.parameters()]
    output = io.StringIO()
    optimizer = torch.optim.AdamW(model.parameters())
    step = train_main.train_epoch(
        model, loader, optimizer, output, epoch=2, global_step=7, num_samples=1
    )
    assert step == 9
    assert model.training
    assert any(
        not torch.equal(p, old)
        for p, old in zip(model.parameters(), before, strict=True)
    )
    rows = [json.loads(line) for line in output.getvalue().splitlines()]
    assert [row["step"] for row in rows] == [8, 9]
    assert [row["num_examples"] for row in rows] == [3, 2]
    for row in rows:
        assert row["split"] == "train"
        assert row["epoch"] == 2
        assert row["elbo"] == pytest.approx(row["ll"] - row["kl"])
        assert row["loss"] == pytest.approx(-row["elbo"])


def test_empty_evaluation_restores_mode(model: vae.VAE) -> None:
    empty = data.DataLoader(
        data.TensorDataset(torch.zeros(0, 5), torch.zeros(0)), batch_size=3
    )
    with pytest.raises(ValueError, match="empty"):
        train_main.evaluate(model, empty, num_samples=1)
    assert model.training


def test_full_training_logs_steps_and_epoch_evaluations(
    model: vae.VAE,
    loader: data.DataLoader[tuple[torch.Tensor, ...]],
    tmp_path: pathlib.Path,
) -> None:
    from tnb_vae.data import dataset as dataset_module

    class InMemoryDataset(dataset_module.Dataset):
        def train_dataloader(self) -> data.DataLoader[tuple[torch.Tensor, ...]]:
            return loader

        def test_dataloader(self) -> data.DataLoader[tuple[torch.Tensor, ...]]:
            return loader

    output = tmp_path / "metrics.jsonl"
    checkpoints = tmp_path / "checkpoints"
    train_main.do_train(
        model,
        InMemoryDataset(),
        3,
        checkpoints,
        1,
        output,
        num_samples=1,
        kl_warmup_epochs=2,
    )
    rows = [json.loads(line) for line in output.read_text().splitlines()]
    assert [row["split"] for row in rows] == ["train", "train", "test"] * 3
    assert [row["step"] for row in rows] == [1, 2, 2, 3, 4, 4, 5, 6, 6]
    assert [row["epoch"] for row in rows] == [1, 1, 1, 2, 2, 2, 3, 3, 3]
    assert [row["kl_weight"] for row in rows] == [
        0.0,
        0.0,
        1.0,
        0.5,
        0.5,
        1.0,
        1.0,
        1.0,
        1.0,
    ]
    for row in rows:
        assert row["objective_loss"] == pytest.approx(
            row["kl_weight"] * row["kl"] - row["ll"]
        )
        assert row["elbo"] == pytest.approx(row["ll"] - row["kl"])
    assert rows[2]["num_examples"] == rows[5]["num_examples"] == 5
    assert (checkpoints / "epoch-000001" / "weights.pt").is_file()
    assert (checkpoints / "epoch-000002" / "weights.pt").is_file()
    before = output.read_text()
    with pytest.raises(FileExistsError):
        train_main.do_train(
            model, InMemoryDataset(), 1, tmp_path / "other", 1, output, num_samples=1
        )
    assert output.read_text() == before


@pytest.mark.parametrize(
    "option", ["--num-epochs", "--checkpoint-every", "--num-samples"]
)
def test_cli_rejects_nonpositive_counts(
    option: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    import sys

    monkeypatch.setattr(
        sys,
        "argv",
        [
            "train",
            "--config",
            "mnist_vae",
            "--checkpoint-dir",
            "ckpt",
            "--metrics-file",
            "metrics.jsonl",
            option,
            "0",
        ],
    )
    with pytest.raises(SystemExit):
        train_main.parse_args()


def test_cli_rejects_unknown_config(monkeypatch: pytest.MonkeyPatch) -> None:
    import sys

    monkeypatch.setattr(
        sys,
        "argv",
        [
            "train",
            "--config",
            "missing-preset",
            "--checkpoint-dir",
            "ckpt",
            "--metrics-file",
            "metrics.jsonl",
        ],
    )
    with pytest.raises(SystemExit):
        train_main.parse_args()
