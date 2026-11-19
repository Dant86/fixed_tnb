"""Prepare frozen XLM-R embeddings from an aligned FLORES-200 archive."""

import argparse
import collections.abc
import csv
import dataclasses
import json
import pathlib
import random
import tarfile
import tempfile

import torch

LANGUAGES = ("eng_Latn", "spa_Latn", "arb_Arab")
ENCODER = "FacebookAI/xlm-roberta-base"


@dataclasses.dataclass(frozen=True)
class Sentence:
    """A translation linked to its aligned sentence and source article."""

    content_id: int
    language_id: int
    source: str
    text: str


def _read_lines(archive: tarfile.TarFile, path: str) -> list[str]:
    name = f"flores200_dataset/{path}"
    try:
        member = archive.getmember(name)
    except KeyError:
        member = archive.getmember(f"./{name}")
    if not member.isfile():
        raise ValueError(f"Expected a regular file: {name}")
    stream = archive.extractfile(member)
    if stream is None:
        raise ValueError(f"Cannot read archive member: {name}")
    with stream:
        return stream.read().decode("utf-8").splitlines()


def read_splits(path: pathlib.Path, seed: int) -> dict[str, list[Sentence]]:
    """Read aligned sentences and partition the public dev split by article."""
    source_rows: dict[str, list[Sentence]] = {}
    start = 0
    with tarfile.open(path) as archive:
        for split in ("dev", "devtest"):
            sources = [
                row["URL"]
                for row in csv.DictReader(
                    _read_lines(archive, f"metadata_{split}.tsv"), delimiter="\t"
                )
            ]
            if not sources or not all(sources):
                raise ValueError(f"Missing source URL in {split}.")
            rows = []
            for language_id, language in enumerate(LANGUAGES):
                texts = _read_lines(archive, f"{split}/{language}.{split}")
                if len(texts) != len(sources) or not all(
                    text.strip() for text in texts
                ):
                    raise ValueError(
                        f"Misaligned or empty translations: {split}/{language}"
                    )
                rows.extend(
                    Sentence(start + index, language_id, source, sentence.strip())
                    for index, (source, sentence) in enumerate(
                        zip(sources, texts, strict=True)
                    )
                )
            source_rows[split] = rows
            start += len(sources)
    test_sources = {row.source for row in source_rows["devtest"]}
    dev = [row for row in source_rows["dev"] if row.source not in test_sources]
    groups = sorted({row.source for row in dev})
    if len(groups) < 2:
        raise ValueError("Need at least two development articles to split.")
    random.Random(seed).shuffle(groups)
    validation = set(groups[: max(1, len(groups) // 5)])
    return {
        "train": [row for row in dev if row.source not in validation],
        "validation": [row for row in dev if row.source in validation],
        "test": source_rows["devtest"],
    }


def prepare(
    splits: dict[str, list[Sentence]],
    encode: collections.abc.Callable[[list[str]], torch.Tensor],
    output: pathlib.Path,
    provenance: dict[str, object],
) -> None:
    """Encode and save aligned embeddings, fitting normalization on train only."""
    if output.exists() or output.is_symlink():
        raise FileExistsError(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=output.parent) as temporary:
        staging = pathlib.Path(temporary)
        matrices = {}
        for name in ("train", "validation", "test"):
            rows = splits[name]
            matrix = encode([row.text for row in rows]).detach().float().cpu()
            if (
                matrix.ndim != 2
                or matrix.shape[0] != len(rows)
                or not len(rows)
                or matrix.size(1) < 1
                or not torch.isfinite(matrix).all()
            ):
                raise ValueError(f"Invalid encoded matrix for {name}.")
            matrices[name] = matrix
        train = matrices["train"]
        mean = train.mean(0)
        scale = train.std(0, unbiased=False).clamp_min(1e-6)
        for name, matrix in matrices.items():
            if matrix.size(1) != train.size(1):
                raise ValueError("Encoder width changed between splits.")
            rows = splits[name]
            torch.save(
                {
                    "embeddings": (matrix - mean) / scale,
                    "language_ids": torch.tensor([row.language_id for row in rows]),
                    "content_ids": torch.tensor([row.content_id for row in rows]),
                },
                staging / f"{name}.pt",
            )
            (staging / f"{name}.json").write_text(
                json.dumps([row.text for row in rows], ensure_ascii=False),
                encoding="utf-8",
            )
        torch.save({"mean": mean, "scale": scale}, staging / "normalization.pt")
        manifest = {
            **provenance,
            "format_version": 1,
            "language_codes": LANGUAGES,
            "embedding_dim": train.size(1),
            "rows_by_split": {name: len(rows) for name, rows in splits.items()},
        }
        (staging / "manifest.json").write_text(
            json.dumps(manifest, indent=2) + "\n", encoding="utf-8"
        )
        if output.exists() or output.is_symlink():
            raise FileExistsError(output)
        staging.rename(output)


def main() -> None:
    """Run multilingual encoding and materialize the prepared dataset."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=pathlib.Path, required=True)
    parser.add_argument("--output-dir", type=pathlib.Path, required=True)
    parser.add_argument("--revision", default="main")
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--max-length", type=int, default=128)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    if args.batch_size < 1 or args.max_length < 3:
        parser.error("Batch size must be positive and max length at least three.")
    if args.output_dir.exists() or args.output_dir.is_symlink():
        parser.error("Output directory already exists.")
    from huggingface_hub import snapshot_download
    from transformers import AutoModel, AutoTokenizer

    snapshot = pathlib.Path(
        snapshot_download(
            ENCODER,
            revision=args.revision,
            allow_patterns=[
                "config.json",
                "tokenizer*",
                "sentencepiece*",
                "model.safetensors",
            ],
        )
    )
    tokenizer = AutoTokenizer.from_pretrained(snapshot)
    model = (
        AutoModel.from_pretrained(snapshot, use_safetensors=True).eval().to(args.device)
    )

    @torch.inference_mode()
    def encode(texts: list[str]) -> torch.Tensor:
        batches = []
        for start in range(0, len(texts), args.batch_size):
            tokens = tokenizer(
                texts[start : start + args.batch_size],
                padding=True,
                truncation=True,
                max_length=args.max_length,
                return_special_tokens_mask=True,
                return_tensors="pt",
            ).to(args.device)
            special = tokens.pop("special_tokens_mask")
            hidden = model(**tokens).last_hidden_state
            mask = (tokens["attention_mask"].bool() & ~special.bool()).unsqueeze(-1)
            pooled = (hidden * mask).sum(1) / mask.sum(1).clamp_min(1)
            batches.append(pooled.cpu())
        return torch.cat(batches)

    prepare(
        read_splits(args.archive, args.seed),
        encode,
        args.output_dir,
        {
            "source": "FLORES-200",
            "encoder": ENCODER,
            "encoder_revision": snapshot.name,
            "pooling": "masked mean excluding special tokens",
            "max_length": args.max_length,
            "split_seed": args.seed,
            "split_group": "source URL",
            "normalization": "train-only per-feature standardization",
        },
    )


if __name__ == "__main__":
    main()
