"""Interface for prepared training and test datasets."""

import abc

import torch
from torch.utils import data


class Dataset(abc.ABC):
    """Provide batching over prepared tensors."""

    @abc.abstractmethod
    def train_dataloader(self) -> data.DataLoader[tuple[torch.Tensor, ...]]:
        """Return batches from the training split."""

    @abc.abstractmethod
    def test_dataloader(self) -> data.DataLoader[tuple[torch.Tensor, ...]]:
        """Return batches from the test split."""
