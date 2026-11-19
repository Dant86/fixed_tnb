"""Probe language and translation retrieval in frozen or spherical embeddings."""

import argparse
import dataclasses
import json
import pathlib
import typing

import torch
from torch.nn import functional
from torch.utils import data as torch_data

from tnb_vae import serialization, vae
from tnb_vae.data import embeddings
from tnb_vae.distributions import spherical


@dataclasses.dataclass(frozen=True)
class Features:
    """Representations and labels from one prepared split."""

    embeddings: torch.Tensor
    languages: torch.Tensor
    contents: torch.Tensor
    mean_directions: torch.Tensor | None
    latents: torch.Tensor | None
    own_latitude: torch.Tensor | None


@torch.inference_mode()
def extract_features(
    loader: torch_data.DataLoader[tuple[torch.Tensor, ...]],
    model: vae.VAE | None,
    num_draws: int,
) -> Features:
    """Collect frozen vectors and optional posterior representations.

    Retrieval uses one actual spherical draw per image. The other draws are
    used to estimate the expected latitude relative to the image's own axis.
    """
    vectors, languages, contents = [], [], []
    directions, latents, latitudes = [], [], []
    for inputs, language_ids, content_ids in loader:
        vectors.append(inputs)
        languages.append(language_ids)
        contents.append(content_ids)
        if model is not None:
            reference = next(model.parameters())
            posterior = model.encode(inputs.to(reference))
            if not isinstance(posterior, spherical.SphericalPosterior):
                raise TypeError("Expected a spherical posterior.")
            z = posterior.sample(torch.Size([num_draws]))
            direction = posterior.mean_direction
            directions.append(direction.cpu())
            latents.append(z[0].cpu())
            latitudes.append((z * direction).sum(-1).mean(0).cpu().unsqueeze(-1))
    return Features(
        torch.cat(vectors),
        torch.cat(languages),
        torch.cat(contents),
        torch.cat(directions) if directions else None,
        torch.cat(latents) if latents else None,
        torch.cat(latitudes) if latitudes else None,
    )


def translation_retrieval(
    vectors: torch.Tensor,
    languages: torch.Tensor,
    contents: torch.Tensor,
) -> dict[str, float]:
    """Measure cross-language top-1 accuracy against aligned content IDs."""
    vectors = functional.normalize(vectors, dim=-1)
    labels = languages.unique()
    hits = queries = 0
    chance = 0.0
    for source in labels:
        for target in labels:
            if source == target:
                continue
            candidates = languages == target
            selected = (languages == source) & torch.isin(
                contents, contents[candidates]
            )
            if not selected.any():
                continue
            matches = (vectors[selected] @ vectors[candidates].T).argmax(dim=-1)
            hits += int((contents[candidates][matches] == contents[selected]).sum())
            count = int(selected.sum())
            queries += count
            chance += count / int(candidates.sum())
    if not queries:
        raise ValueError("No cross-language aligned pairs in the evaluation split.")
    return {"top1": hits / queries, "chance": chance / queries}


def _language_accuracy(
    train: torch.Tensor,
    train_labels: torch.Tensor,
    test: torch.Tensor,
    test_labels: torch.Tensor,
) -> float:
    labels = train_labels.unique()
    centroids = torch.stack([train[train_labels == label].mean(0) for label in labels])
    predicted = labels[torch.cdist(test, centroids).argmin(dim=-1)]
    return (predicted == test_labels).float().mean().item()


def _language_axis(features: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
    centres = torch.stack(
        [features[labels == label].mean(0) for label in labels.unique()]
    )
    centered = centres - centres.mean(dim=0)
    return torch.linalg.svd(centered, full_matrices=False).Vh[0]


def _retrieval(features: torch.Tensor, test: Features) -> dict[str, float]:
    return translation_retrieval(features, test.languages, test.contents)


def probe(train: Features, test: Features) -> dict[str, object]:
    """Fit language probes on train and score held-out content."""
    if torch.isin(test.contents, train.contents).any():
        raise ValueError("Content IDs overlap between train and test.")
    result: dict[str, object] = {
        "input_translation_retrieval": _retrieval(test.embeddings, test),
        "input_language_accuracy": _language_accuracy(
            train.embeddings, train.languages, test.embeddings, test.languages
        ),
    }
    if train.latents is None or test.latents is None:
        return result

    train_latents = functional.normalize(train.latents, dim=-1)
    test_latents = functional.normalize(test.latents, dim=-1)
    axis = _language_axis(train_latents, train.languages)
    train_latitude = train_latents @ axis[:, None]
    test_latitude = test_latents @ axis[:, None]
    tangent = test_latents - test_latitude * axis
    result["latent_translation_retrieval"] = _retrieval(test_latents, test)
    result["tangent_translation_retrieval"] = _retrieval(tangent, test)
    result["global_latitude_language_accuracy"] = _language_accuracy(
        train_latitude, train.languages, test_latitude, test.languages
    )
    if test.mean_directions is not None:
        result["mu_translation_retrieval"] = _retrieval(test.mean_directions, test)
    if train.own_latitude is not None and test.own_latitude is not None:
        result["own_latitude_language_accuracy"] = _language_accuracy(
            train.own_latitude, train.languages, test.own_latitude, test.languages
        )
    return result


def main() -> None:
    """Run baseline probes and optionally evaluate a language VAE checkpoint."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--data-dir", type=pathlib.Path, default=pathlib.Path("data/language")
    )
    parser.add_argument("--checkpoint", type=pathlib.Path)
    parser.add_argument("--num-draws", type=int, default=32)
    parser.add_argument("--split", choices=("validation", "test"), default="test")
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    if args.num_draws < 1:
        parser.error("--num-draws must be positive.")
    split = typing.cast(embeddings.Split, args.split)
    torch.manual_seed(args.seed)
    model = (
        serialization.load_checkpoint(args.checkpoint).eval()
        if args.checkpoint
        else None
    )
    descriptor = (
        model.config.dataset
        if model is not None
        else embeddings.EmbeddingDatasetDescriptor(args.data_dir)
    )
    if not isinstance(descriptor, embeddings.EmbeddingDatasetDescriptor):
        parser.error("Checkpoint must use an embedding dataset.")
    dataset = embeddings.EmbeddingDataset(
        dataclasses.replace(descriptor, root=args.data_dir)
    )
    loader = (
        dataset.validation_dataloader()
        if split == "validation"
        else dataset.test_dataloader()
    )
    report = probe(
        extract_features(dataset.train_dataloader(), model, args.num_draws),
        extract_features(loader, model, args.num_draws),
    )
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
