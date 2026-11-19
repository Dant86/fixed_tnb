"""Offline coverage of aligned embedding preparation and language VAE training."""

import dataclasses
import io
import json
import pathlib
import tarfile

import pytest
import torch

from apps.data_ingestion.language import ingest_language
from apps.training import train_main
from tnb_vae import data, presets, serialization, vae
from tnb_vae.data import embeddings
from tnb_vae.serialization import config_codec


def _synthetic_flores(path: pathlib.Path) -> None:
    with tarfile.open(path, "w:gz") as archive:
        for split, sources in (
            ("dev", ["a", "a", "b", "c", "d", "shared"]),
            ("devtest", ["shared", "held-out"]),
        ):
            members = {f"metadata_{split}.tsv": "URL\n" + "\n".join(sources)}
            for language in ingest_language.LANGUAGES:
                members[f"{split}/{language}.{split}"] = "\n".join(
                    f"{split} {row} {language}" for row in range(len(sources))
                )
            for filename, content in members.items():
                raw = content.encode()
                entry = tarfile.TarInfo(f"./flores200_dataset/{filename}")
                entry.size = len(raw)
                archive.addfile(entry, io.BytesIO(raw))


@pytest.fixture
def prepared(tmp_path: pathlib.Path) -> embeddings.EmbeddingDataset:
    archive = tmp_path / "flores.tar.gz"
    _synthetic_flores(archive)
    splits = ingest_language.read_splits(archive, seed=3)
    assert splits == ingest_language.read_splits(archive, seed=3)
    dev = [row for split in ("train", "validation") for row in splits[split]]
    assert sum(row.source == "shared" for row in dev) == 0
    assert {row.source for row in splits["train"]}.isdisjoint(
        row.source for row in splits["validation"]
    )
    for rows in splits.values():
        for content_id in {row.content_id for row in rows}:
            languages = sorted(
                row.language_id for row in rows if row.content_id == content_id
            )
            assert languages == [0, 1, 2]

    def encode(texts: list[str]) -> torch.Tensor:
        return torch.tensor(
            [
                [int(text.split()[1]), len(text), int(text.startswith("devtest"))]
                for text in texts
            ],
            dtype=torch.float32,
        )

    output = tmp_path / "prepared"
    ingest_language.prepare(splits, encode, output, {"encoder_revision": "stub"})
    manifest = json.loads((output / "manifest.json").read_text())
    assert manifest["encoder_revision"] == "stub"
    assert manifest["embedding_dim"] == 3
    stats = torch.load(output / "normalization.pt", weights_only=True)
    torch.testing.assert_close(
        stats["mean"], encode([row.text for row in splits["train"]]).mean(0)
    )
    descriptor = embeddings.EmbeddingDatasetDescriptor(
        output, batch_size=5, embedding_dim=3
    )
    dataset = data.build_dataset(descriptor)
    assert isinstance(dataset, embeddings.EmbeddingDataset)
    return dataset


def test_prepared_vectors_and_retrieval(prepared: embeddings.EmbeddingDataset) -> None:
    inputs, languages, contents = next(iter(prepared.test_dataloader()))
    index = (languages == 0).nonzero()[0].item()
    matches = prepared.nearest_neighbors(
        inputs[index], split="test", k=1, language_id=0
    )[0]
    assert matches[0].content_id == contents[index].item()
    assert matches[0].language_id == 0
    assert matches[0].similarity == pytest.approx(1)
    assert matches[0].text.endswith("eng_Latn")


@pytest.mark.parametrize("family", ["tnbbeta", "vmf", "power_spherical"])
def test_language_training_and_checkpoint(
    family: str,
    prepared: embeddings.EmbeddingDataset,
    tmp_path: pathlib.Path,
) -> None:
    preset = presets.CONFIG_REGISTRY[f"language_{family}_d16"]
    inputs = dataclasses.replace(preset.posterior.backbone, input_dim=3)
    config = vae.VAEConfig(
        dataclasses.replace(preset.posterior, backbone=inputs),
        dataclasses.replace(preset.likelihood, output_dim=3),
        prepared.descriptor,
    )
    model = vae.VAE(config)
    metrics = tmp_path / "metrics.jsonl"
    directory = tmp_path / "checkpoints"
    train_main.do_train(model, prepared, 2, directory, 1, metrics, num_samples=2)
    loaded = serialization.load_checkpoint(directory / "epoch-000002")
    assert loaded.config == config
    for name, tensor in loaded.state_dict().items():
        torch.testing.assert_close(tensor, model.state_dict()[name])
    records = [json.loads(line) for line in metrics.read_text().splitlines()]
    assert [row["split"] for row in records if row["split"] != "train"] == [
        "validation",
        "validation",
        "test",
    ]


def test_shipped_language_presets_round_trip() -> None:
    for family in ("tnbbeta", "vmf", "power_spherical"):
        for suffix in ("", "_d16"):
            config = presets.CONFIG_REGISTRY[f"language_{family}{suffix}"]
            restored = config_codec.decode_config(config_codec.encode_config(config))
            assert restored == config


def test_translation_probe_uses_cross_language_content_ids() -> None:
    from apps.evaluation import language

    vectors = torch.tensor([[1.0, 0.0], [0.0, 1.0], [0.0, 1.0], [1.0, 0.0]])
    languages = torch.tensor([0, 0, 1, 1])
    contents = torch.tensor([10, 11, 11, 10])
    assert language.translation_retrieval(vectors, languages, contents) == {
        "top1": 1.0,
        "chance": 0.5,
    }
