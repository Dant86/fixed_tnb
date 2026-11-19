"""Descriptors and loaders for prepared datasets."""

from __future__ import annotations

from tnb_vae.data.dataset import Dataset
from tnb_vae.data.factory import build_dataset

__all__ = ["build_dataset", "Dataset"]
