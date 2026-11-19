"""Tests for fixed MNIST realizations and prepared dataset loading."""

import pathlib

import pytest
import torch

from apps.data_ingestion.mnist import ingest_mnist
from tnb_vae.data import factory, mnist


def test_preprocessing_is_seeded_binary_flat_and_rng_isolated() -> None:
    images = torch.full((20, 28, 28), 128, dtype=torch.uint8)
    images[0].zero_()
    images[1].fill_(255)
    state = torch.random.get_rng_state()
    first = ingest_mnist.binarize_images(images, torch.Generator().manual_seed(0))
    second = ingest_mnist.binarize_images(images, torch.Generator().manual_seed(0))
    different = ingest_mnist.binarize_images(images, torch.Generator().manual_seed(1))
    assert torch.equal(first, second)
    assert not torch.equal(first, different)
    assert torch.equal(state, torch.random.get_rng_state())
    assert first.shape == (20, 784)
    assert first.dtype == torch.float32
    assert ((first == 0) | (first == 1)).all()
    assert first[0].sum() == 0
    assert first[1].sum() == 784
    assert 0.47 < first[2:].mean().item() < 0.53


def test_prepared_split_round_trip(tmp_path: pathlib.Path) -> None:
    images = torch.full((5, 28, 28), 128, dtype=torch.uint8)
    labels = torch.arange(5)
    for split in ("train", "test"):
        ingest_mnist.save_split(images, labels, tmp_path / f"{split}.pt", seed=0)
    dataset = factory.build_dataset(mnist.MNISTDescriptor(tmp_path, batch_size=3))
    batches = list(dataset.train_dataloader())
    assert [batch[0].shape for batch in batches] == [(3, 784), (2, 784)]
    actual = torch.cat([batch[0] for batch in batches])
    repeated = torch.cat([batch[0] for batch in dataset.train_dataloader()])
    assert torch.equal(actual, repeated)
    assert torch.equal(torch.cat([batch[1] for batch in batches]), labels)
    assert len(list(dataset.test_dataloader())) == 2


def test_invalid_prepared_split_is_rejected(tmp_path: pathlib.Path) -> None:
    torch.save(
        {"images": torch.zeros(2, 28, 28), "labels": torch.arange(2)},
        tmp_path / "train.pt",
    )
    with pytest.raises(ValueError, match="784"):
        factory.build_dataset(mnist.MNISTDescriptor(tmp_path))


def test_missing_prepared_data_is_actionable(tmp_path: pathlib.Path) -> None:
    with pytest.raises(FileNotFoundError, match="ingest"):
        factory.build_dataset(mnist.MNISTDescriptor(tmp_path))


def test_ingestion_materializes_both_splits_reproducibly(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    class RawMNIST:
        def __init__(self, root: pathlib.Path, train: bool, download: bool) -> None:
            assert root.name == "raw"
            assert download is False
            self.data = torch.full((4 if train else 2, 28, 28), 128, dtype=torch.uint8)
            self.targets = torch.arange(len(self.data))

    monkeypatch.setattr(ingest_mnist.datasets, "MNIST", RawMNIST)
    state = torch.random.get_rng_state()
    ingest_mnist.ingest_mnist(tmp_path / "first", seed=17)
    ingest_mnist.ingest_mnist(tmp_path / "second", seed=17)
    assert torch.equal(state, torch.random.get_rng_state())
    for split, count, seed in [("train", 4, 17), ("test", 2, 18)]:
        first = torch.load(tmp_path / "first" / f"{split}.pt", weights_only=True)
        second = torch.load(tmp_path / "second" / f"{split}.pt", weights_only=True)
        assert first["seed"] == seed
        assert first["images"].shape == (count, 784)
        assert torch.equal(first["images"], second["images"])
        assert torch.equal(first["labels"], torch.arange(count))


@pytest.mark.parametrize("kind", ["missing", "labels", "dtype"])
def test_loader_rejects_incompatible_schema(tmp_path: pathlib.Path, kind: str) -> None:
    images = torch.zeros(2, 784)
    labels = torch.arange(2)
    payload = {"images": images, "labels": labels}
    if kind == "missing":
        del payload["labels"]
    elif kind == "labels":
        payload["labels"] = torch.arange(3)
    else:
        payload["images"] = images.to(torch.uint8)
    torch.save(payload, tmp_path / "train.pt")
    with pytest.raises(ValueError):
        factory.build_dataset(mnist.MNISTDescriptor(tmp_path))


def test_cli_defaults_to_fixed_seed(monkeypatch: pytest.MonkeyPatch) -> None:
    import sys

    monkeypatch.setattr(sys, "argv", ["ingest_mnist", "--output-dir", "data/mnist"])
    args = ingest_mnist.parse_args()
    assert args.seed == 0
    assert args.download is False
    assert args.output_dir == pathlib.Path("data/mnist")
