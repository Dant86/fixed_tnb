"""Load frozen embeddings and retrieve their aligned source text."""

import dataclasses
import json
import pathlib
import typing

import torch
from torch.nn import functional
from torch.utils import data

from tnb_vae.data import dataset

type Split = typing.Literal["train", "validation", "test"]


@dataclasses.dataclass(frozen=True)
class EmbeddingDatasetDescriptor:
    """Configure a prepared embedding dataset.

    Attributes:
        root: Directory containing prepared tensor splits and text sidecars.
        batch_size: Maximum number of rows in a batch.
        embedding_dim: Width of the prepared embeddings.
    """

    root: pathlib.Path
    batch_size: int = 100
    embedding_dim: int = 768

    def __post_init__(self) -> None:
        """Validate width and batching configuration."""
        if min(self.batch_size, self.embedding_dim) < 1:
            raise ValueError("batch_size and embedding_dim must be positive.")


@dataclasses.dataclass(frozen=True)
class Neighbor:
    """A source sentence and its similarity to a decoded embedding."""

    text: str
    language_id: int
    content_id: int
    similarity: float


def _load_split(path: pathlib.Path, width: int) -> data.TensorDataset:
    if not path.is_file():
        raise FileNotFoundError(
            f"Missing {path}. Run the language ingestion app first."
        )
    payload = torch.load(path, map_location="cpu", weights_only=True)
    fields = ("embeddings", "language_ids", "content_ids")
    if not isinstance(payload, dict) or not set(fields) <= payload.keys():
        raise ValueError(
            f"{path} must contain embeddings, language_ids, and content_ids."
        )
    vectors, languages, contents = (payload[name] for name in fields)
    if not all(
        isinstance(tensor, torch.Tensor) for tensor in (vectors, languages, contents)
    ):
        raise ValueError(f"{path} fields must all be tensors.")
    if (
        vectors.ndim != 2
        or vectors.shape[1] != width
        or vectors.shape[0] == 0
        or vectors.dtype != torch.float32
        or not torch.isfinite(vectors).all()
    ):
        raise ValueError(
            f"{path} requires finite float32 embeddings with shape [N, {width}]."
        )
    for ids in (languages, contents):
        if ids.shape != (len(vectors),) or ids.dtype != torch.int64 or (ids < 0).any():
            raise ValueError(
                f"{path} IDs must be nonnegative int64 tensors of shape [N]."
            )
    return data.TensorDataset(vectors, languages, contents)


class EmbeddingDataset(dataset.Dataset):
    """Batch frozen vectors and their metadata without running a text encoder."""

    def __init__(self, descriptor: EmbeddingDatasetDescriptor) -> None:
        """Load all prepared splits from the descriptor's root."""
        self.descriptor = descriptor
        split_names: tuple[Split, ...] = ("train", "validation", "test")
        self._splits = {
            name: _load_split(descriptor.root / f"{name}.pt", descriptor.embedding_dim)
            for name in split_names
        }

    def _loader(self, split: Split) -> data.DataLoader[tuple[torch.Tensor, ...]]:
        return data.DataLoader(
            self._splits[split], batch_size=self.descriptor.batch_size
        )

    def train_dataloader(self) -> data.DataLoader[tuple[torch.Tensor, ...]]:
        """Return batches of training vectors, language IDs, and content IDs."""
        return self._loader("train")

    def validation_dataloader(self) -> data.DataLoader[tuple[torch.Tensor, ...]]:
        """Return validation batches for per-epoch monitoring."""
        return self._loader("validation")

    def test_dataloader(self) -> data.DataLoader[tuple[torch.Tensor, ...]]:
        """Return held-out batches for final evaluation."""
        return self._loader("test")

    @torch.no_grad()
    def nearest_neighbors(
        self,
        queries: torch.Tensor,
        *,
        split: Split = "train",
        language_id: int | None = None,
        k: int = 3,
    ) -> list[list[Neighbor]]:
        """Retrieve text by cosine similarity in prepared embedding space.

        Args:
            queries: Decoder means with shape [D] or [N, D].
            split: Split to search. Defaults to the training corpus.
            language_id: Optional language filter from the dataset manifest.
            k: Maximum neighbors returned per query.

        Returns:
            Neighbors of each query, sorted by descending similarity.

        Raises:
            ValueError: If shapes, query values, or the text sidecar are invalid.
        """
        if queries.ndim == 1:
            queries = queries.unsqueeze(0)
        if (
            queries.ndim != 2
            or queries.shape[-1] != self.descriptor.embedding_dim
            or k < 1
            or not torch.isfinite(queries).all()
        ):
            raise ValueError("Expected finite [N, D] queries and positive k.")
        vectors, languages, contents = self._splits[split].tensors
        texts = json.loads(
            (self.descriptor.root / f"{split}.json").read_text(encoding="utf-8")
        )
        if (
            not isinstance(texts, list)
            or len(texts) != len(vectors)
            or not all(isinstance(text, str) for text in texts)
        ):
            raise ValueError("Text sidecar must contain one string per embedding.")
        candidates = torch.arange(len(vectors))
        if language_id is not None:
            candidates = candidates[languages == language_id]
        if not candidates.numel():
            return [[] for _ in queries]
        unit_query = functional.normalize(queries.to(vectors), dim=-1)
        unit_vectors = functional.normalize(vectors[candidates], dim=-1)
        scores, local = (unit_query @ unit_vectors.T).topk(min(k, len(candidates)))
        return [
            [
                Neighbor(
                    texts[index], int(languages[index]), int(contents[index]), score
                )
                for index, score in zip(indices, similarities, strict=True)
            ]
            for indices, similarities in zip(
                candidates[local].tolist(), scores.tolist(), strict=True
            )
        ]
