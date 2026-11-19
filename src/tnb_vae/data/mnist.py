"""Load fixed, binarized MNIST realizations produced by ingestion."""

import dataclasses
import pathlib

import torch
from torch.utils import data

from tnb_vae.data import dataset


@dataclasses.dataclass(frozen=True)
class MNISTDescriptor:
    """Describe the location and batching of prepared MNIST data.

    Attributes:
        root: Directory containing train.pt and test.pt.
        batch_size: Maximum number of samples in each batch.
    """

    root: pathlib.Path
    batch_size: int = 100

    def __post_init__(self) -> None:
        """Validate the descriptor dimensions."""
        if self.batch_size < 1:
            raise ValueError("batch_size must be positive.")


def _load_split(path: pathlib.Path) -> data.TensorDataset:
    if not path.is_file():
        raise FileNotFoundError(f"Missing {path}. Run the MNIST ingestion app first.")
    payload = torch.load(path, map_location="cpu", weights_only=True)
    if not isinstance(payload, dict):
        raise ValueError(f"{path} must contain an images/labels dictionary.")
    images = payload.get("images")
    labels = payload.get("labels")
    if not isinstance(images, torch.Tensor) or not isinstance(labels, torch.Tensor):
        raise ValueError(f"{path} must contain images and labels tensors.")
    if images.ndim != 2 or images.shape[1] != 784 or images.dtype != torch.float32:
        raise ValueError(f"{path}: images must be float32 with shape [N, 784].")
    if labels.shape != (images.shape[0],) or labels.dtype != torch.int64:
        raise ValueError(f"{path}: labels must be int64 with shape [N].")
    return data.TensorDataset(images, labels)


class MNISTDataset(dataset.Dataset):
    """Batch already prepared tensors without sampling or image transforms."""

    def __init__(self, descriptor: MNISTDescriptor) -> None:
        """Load both prepared splits once from the descriptor's root."""
        self.descriptor = descriptor
        self._train = _load_split(descriptor.root / "train.pt")
        self._test = _load_split(descriptor.root / "test.pt")

    def train_dataloader(self) -> data.DataLoader[tuple[torch.Tensor, ...]]:
        """Return training batches in stored order."""
        return data.DataLoader(self._train, batch_size=self.descriptor.batch_size)

    def test_dataloader(self) -> data.DataLoader[tuple[torch.Tensor, ...]]:
        """Return test batches in stored order."""
        return data.DataLoader(self._test, batch_size=self.descriptor.batch_size)
