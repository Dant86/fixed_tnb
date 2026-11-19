"""Build datasets from descriptors without class registration."""

from tnb_vae.data import embeddings, mnist

type DatasetDescriptor = mnist.MNISTDescriptor | embeddings.EmbeddingDatasetDescriptor


def build_dataset(
    descriptor: DatasetDescriptor,
) -> mnist.MNISTDataset | embeddings.EmbeddingDataset:
    """Load the prepared dataset described by descriptor.

    Args:
        descriptor: Dataset location and batching configuration.

    Returns:
        A dataset providing training and test loaders.

    Raises:
        TypeError: If the descriptor type is unsupported.
        FileNotFoundError: If ingestion has not produced the requested files.
        ValueError: If the saved tensor schema is incompatible.
    """
    if isinstance(descriptor, mnist.MNISTDescriptor):
        return mnist.MNISTDataset(descriptor)
    if isinstance(descriptor, embeddings.EmbeddingDatasetDescriptor):
        return embeddings.EmbeddingDataset(descriptor)
    raise TypeError(f"Unsupported dataset descriptor: {type(descriptor).__name__}")
