"""Save and load self-contained, versioned VAE model checkpoints."""

import json
import pathlib
import tempfile

import torch

from tnb_vae import vae
from tnb_vae.serialization import config_codec

_FORMAT_VERSION = 1


def save_checkpoint(model: vae.VAE, directory: str | pathlib.Path) -> None:
    """Save model configuration and tensor weights to a new directory.

    Writes are staged in a sibling temporary directory and published after both
    files succeed. Callers must not save concurrently to the same destination.
    Optimizer state, random state, progress, and train/eval mode are not saved.

    Args:
        model: VAE whose configuration and registered state should be saved.
        directory: New checkpoint directory; parent directories are created.

    Raises:
        FileExistsError: If the destination already exists, even if empty.
        ValueError: If the model configuration cannot be decoded.
        OSError: If a filesystem operation fails.
    """
    destination = pathlib.Path(directory)
    if destination.exists() or destination.is_symlink():
        raise FileExistsError(f"Checkpoint destination already exists: {destination}")
    encoded = config_codec.encode_config(model.config)
    config_codec.decode_config(encoded)
    metadata = {"format_version": _FORMAT_VERSION, "config": encoded}
    state = {
        name: tensor.detach().cpu().clone()
        for name, tensor in model.state_dict().items()
    }
    destination.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(
        prefix=f".{destination.name}-", dir=destination.parent
    ) as temporary:
        staging = pathlib.Path(temporary)
        (staging / "config.json").write_text(
            json.dumps(metadata, indent=2) + "\n", encoding="utf-8"
        )
        torch.save(state, staging / "weights.pt")
        if destination.exists() or destination.is_symlink():
            raise FileExistsError(
                f"Checkpoint destination already exists: {destination}"
            )
        staging.rename(destination)


def load_checkpoint(
    directory: str | pathlib.Path, *, device: str | torch.device = "cpu"
) -> vae.VAE:
    """Construct a VAE from a checkpoint without using presets or loading data.

    Tensor dtypes are restored exactly. The returned model is in training mode;
    call eval() for inference. Weights are read on CPU before device movement.

    Args:
        directory: Directory containing config.json and weights.pt.
        device: Destination device for the restored model, defaulting to CPU.

    Returns:
        A newly constructed VAE with strictly restored parameters and buffers.

    Raises:
        FileNotFoundError: If a checkpoint file is missing.
        ValueError: If metadata or the tensor dictionary is malformed.
        RuntimeError: If tensor keys or shapes do not match the architecture.
    """
    source = pathlib.Path(directory)
    metadata = json.loads((source / "config.json").read_text(encoding="utf-8"))
    if not isinstance(metadata, dict) or set(metadata) != {"format_version", "config"}:
        raise ValueError("Expected checkpoint format_version and config fields.")
    version = metadata["format_version"]
    if type(version) is not int or version != _FORMAT_VERSION:
        raise ValueError(f"Unsupported checkpoint format version: {version!r}")
    config = config_codec.decode_config(metadata["config"])
    state = torch.load(source / "weights.pt", map_location="cpu", weights_only=True)
    if not isinstance(state, dict) or not all(
        isinstance(name, str) and isinstance(tensor, torch.Tensor)
        for name, tensor in state.items()
    ):
        raise ValueError("Checkpoint weights must be a string-to-tensor dictionary.")
    model = vae.VAE(config)
    # Assign the saved tensors so construction's default dtype cannot cast them.
    model.load_state_dict(state, strict=True, assign=True)
    return model.to(device=device)
