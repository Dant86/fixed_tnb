"""Download MNIST and persist a fixed, flattened Bernoulli realization."""

import argparse
import dataclasses
import logging
import pathlib

import torch
from torchvision import datasets

logger = logging.getLogger(__name__)


@dataclasses.dataclass(frozen=True)
class CLIArgs:
    """Describe ingestion options.

    Attributes:
        output_dir: Directory for raw downloads and prepared split files.
        download: Whether missing raw MNIST files may be downloaded.
        seed: Seed used to construct each fixed binary realization.
    """

    output_dir: pathlib.Path
    download: bool
    seed: int


def parse_args() -> CLIArgs:
    """Parse command-line options for MNIST ingestion."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=pathlib.Path, required=True)
    parser.add_argument(
        "--download", action="store_true", help="Download missing raw files."
    )
    parser.add_argument(
        "--seed", type=int, default=0, help="Fixed realization seed (default: 0)."
    )
    args = parser.parse_args()
    return CLIArgs(args.output_dir, args.download, args.seed)


def binarize_images(images: torch.Tensor, generator: torch.Generator) -> torch.Tensor:
    """Draw one binary realization from raw MNIST pixel intensities.

    Args:
        images: CPU uint8 images with shape [N, 28, 28].
        generator: Dedicated CPU random generator for reproducible sampling.

    Returns:
        Float32 binary images with shape [N, 784].

    Raises:
        ValueError: If the raw images have an incompatible shape or dtype.
    """
    if images.ndim != 3 or images.shape[1:] != (28, 28) or images.dtype != torch.uint8:
        raise ValueError("Expected uint8 MNIST images with shape [N, 28, 28].")
    probabilities = (
        images.to(dtype=torch.float32, device="cpu").flatten(start_dim=1) / 255
    )
    return torch.bernoulli(probabilities, generator=generator)


def save_split(
    images: torch.Tensor, labels: torch.Tensor, destination: pathlib.Path, seed: int
) -> None:
    """Prepare and save a split without modifying the global random state.

    Args:
        images: Raw uint8 MNIST images.
        labels: Integer class labels with shape [N].
        destination: Path of the prepared tensor file.
        seed: Seed for this split's dedicated random generator.

    Raises:
        ValueError: If labels do not match the images or have the wrong dtype.
    """
    if labels.shape != (images.shape[0],) or labels.dtype != torch.int64:
        raise ValueError("Expected int64 labels with shape [N].")
    generator = torch.Generator().manual_seed(seed)
    binary = binarize_images(images, generator)
    destination.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"images": binary, "labels": labels.cpu(), "seed": seed}, destination)


def ingest_mnist(
    output_dir: pathlib.Path, download: bool = False, seed: int = 0
) -> None:
    """Materialize train and test splits from raw MNIST.

    Args:
        output_dir: Directory for raw files and train.pt/test.pt.
        download: Whether torchvision may download missing source files.
        seed: Training seed; the test split uses seed + 1 modulo 2**63.
    """
    for split, train, split_seed in (
        ("train", True, seed),
        ("test", False, (seed + 1) % (2**63)),
    ):
        raw = datasets.MNIST(root=output_dir / "raw", train=train, download=download)
        destination = output_dir / f"{split}.pt"
        logger.info("Preparing %s with seed %d", destination, split_seed)
        save_split(raw.data, raw.targets, destination, split_seed)


def main() -> None:
    """Run preprocessing using the command-line options."""
    logging.basicConfig(level=logging.INFO)
    args = parse_args()
    ingest_mnist(args.output_dir, args.download, args.seed)


if __name__ == "__main__":
    main()
