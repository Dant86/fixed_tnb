"""Train a VAE and stream training/test metrics to JSONL."""

import argparse
import dataclasses
import json
import logging
import math
import pathlib
import typing

import torch
from torch import distributions
from torch.utils import data as torch_data

from tnb_vae import data, presets, serialization, vae
from tnb_vae.data import embeddings
from tnb_vae.distributions import AnisotropicSphericalTNBBeta, spherical
from tnb_vae.distributions._spherical import log_surface_area

logger = logging.getLogger(__name__)


@dataclasses.dataclass(frozen=True)
class CLIArgs:
    """Validated training options.

    Attributes:
        config: Name of a registered VAE configuration.
        n_epochs: Number of training epochs.
        checkpoint_every: Epoch interval between model checkpoints.
        checkpoint_dir: Parent directory for numbered checkpoints.
        metrics_file: New JSONL file for step and test metrics.
        num_samples: Monte Carlo samples per observation.
        learning_rate: AdamW learning rate.
        seed: Optional seed for model initialization and sampling.
        kl_warmup_epochs: Epochs to ramp the training KL weight from zero to one.
    """

    config: str
    n_epochs: int
    checkpoint_every: int
    checkpoint_dir: pathlib.Path
    metrics_file: pathlib.Path
    num_samples: int
    learning_rate: float
    kl_warmup_epochs: int
    seed: int | None


@dataclasses.dataclass(frozen=True)
class BatchMetrics:
    """Differentiable minibatch means of KL and reconstruction log likelihood.

    Attributes:
        kl: Mean KL divergence to the posterior family’s prior.
        ll: Mean reconstruction log likelihood, summed over features.
    """

    kl: torch.Tensor
    ll: torch.Tensor

    @property
    def elbo(self) -> torch.Tensor:
        """Return the mean evidence lower bound."""
        return self.ll - self.kl


@dataclasses.dataclass(frozen=True)
class EvaluationMetrics:
    """Example-weighted test-set means.

    Attributes:
        kl: Mean KL divergence per observation.
        ll: Mean reconstruction log likelihood per observation.
        num_examples: Number of observations evaluated.
    """

    kl: float
    ll: float
    num_examples: int

    @property
    def elbo(self) -> float:
        """Return the mean evidence lower bound."""
        return self.ll - self.kl


def _positive_int(value: str) -> int:
    parsed = int(value)
    if parsed < 1:
        raise argparse.ArgumentTypeError("Must be a positive integer.")
    return parsed


def _positive_float(value: str) -> float:
    parsed = float(value)
    if not math.isfinite(parsed) or parsed <= 0:
        raise argparse.ArgumentTypeError("Must be a finite positive number.")
    return parsed


def parse_args() -> CLIArgs:
    """Parse required paths and validated numerical training options."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True, help="Config name in registry.")
    parser.add_argument("--num-epochs", default=100, type=_positive_int)
    parser.add_argument(
        "--checkpoint-every",
        default=5,
        type=_positive_int,
        help="Checkpoint interval in epochs; evaluation runs every epoch.",
    )
    parser.add_argument("--checkpoint-dir", type=pathlib.Path, required=True)
    parser.add_argument(
        "--metrics-file",
        type=pathlib.Path,
        required=True,
        help="New JSONL output file; existing files are not overwritten.",
    )
    parser.add_argument("--num-samples", default=100, type=_positive_int)
    parser.add_argument("--learning-rate", default=1e-3, type=_positive_float)
    parser.add_argument(
        "--kl-warmup-epochs",
        default=0,
        type=int,
        help="Linearly ramp the training KL weight from zero (default: disabled).",
    )
    parser.add_argument("--seed", type=int)
    args = parser.parse_args()
    if args.kl_warmup_epochs < 0:
        parser.error("--kl-warmup-epochs must be nonnegative.")
    try:
        presets.CONFIG_REGISTRY[args.config]
    except KeyError:
        parser.error(f"Unknown config name: {args.config!r}")
    return CLIArgs(
        args.config,
        args.num_epochs,
        args.checkpoint_every,
        args.checkpoint_dir,
        args.metrics_file,
        args.num_samples,
        args.learning_rate,
        args.kl_warmup_epochs,
        args.seed,
    )


def compute_metrics(
    model: vae.VAE, inputs: torch.Tensor, num_samples: int
) -> BatchMetrics:
    """Compute differentiable minibatch means for the VAE objective.

    Args:
        model: VAE with a supported spherical or Gaussian posterior.
        inputs: Batch of observations with shape [batch, features].
        num_samples: Number of reparameterized samples per observation.

    Returns:
        KL and log likelihood averaged over observations and Monte Carlo samples.

    Raises:
        TypeError: If the posterior family is unsupported.
        ValueError: If num_samples is not positive.
        FloatingPointError: If a metric is nonfinite.
    """
    if num_samples < 1:
        raise ValueError("num_samples must be positive.")
    parameter = next(model.parameters())
    inputs = inputs.to(device=parameter.device, dtype=parameter.dtype)
    posterior = model.encode(inputs)
    if not (
        isinstance(
            posterior,
            (
                spherical.SphericalPosterior,
                AnisotropicSphericalTNBBeta,
                distributions.LowRankMultivariateNormal,
            ),
        )
        or (
            isinstance(posterior, distributions.Independent)
            and isinstance(posterior.base_dist, distributions.Normal)
            and posterior.reinterpreted_batch_ndims == 1
        )
    ):
        raise TypeError(
            "Training requires a supported spherical or Gaussian posterior."
        )
    latent = posterior.rsample((num_samples,))
    if isinstance(posterior, spherical.SphericalPosterior):
        kl = posterior.kl_to_uniform().mean()
    elif isinstance(posterior, AnisotropicSphericalTNBBeta):
        kl = posterior.log_prob(latent).mean() + log_surface_area(
            posterior.event_shape[0]
        )
    else:
        # Analytic cross-entropy against N(0, I) uses only the marginal variances.
        cross_entropy = 0.5 * (
            posterior.mean.square() + posterior.variance + math.log(2 * math.pi)
        ).sum(dim=-1)
        kl = (cross_entropy - posterior.entropy()).mean()
    ll = model.decode(latent).log_prob(inputs).sum(dim=-1).mean()
    metrics = BatchMetrics(kl, ll)
    if not all(torch.isfinite(value).item() for value in (kl, ll, metrics.elbo)):
        raise FloatingPointError("Nonfinite KL, LL, or ELBO encountered.")
    return metrics


def _write_metrics(
    stream: typing.TextIO,
    *,
    split: str,
    epoch: int,
    step: int,
    num_examples: int,
    kl: float,
    ll: float,
    kl_weight: float = 1.0,
) -> None:
    record = {
        "split": split,
        "epoch": epoch,
        "step": step,
        "num_examples": num_examples,
        "kl": kl,
        "ll": ll,
        "elbo": ll - kl,
        "loss": kl - ll,
        "kl_weight": kl_weight,
        "objective_loss": kl_weight * kl - ll,
    }
    stream.write(json.dumps(record, allow_nan=False) + "\n")
    stream.flush()


def train_epoch(
    model: vae.VAE,
    loader: torch_data.DataLoader[tuple[torch.Tensor, ...]],
    optimizer: torch.optim.Optimizer,
    metrics_stream: typing.TextIO,
    *,
    epoch: int,
    global_step: int,
    num_samples: int,
    kl_weight: float = 1.0,
) -> int:
    """Optimize one epoch and write metrics for every completed update.

    Args:
        model: Model to train.
        loader: Training batches of observations and labels.
        optimizer: Optimizer owning the model's parameters.
        metrics_stream: Writable JSONL stream.
        epoch: One-based epoch number.
        global_step: Number of previously completed optimizer updates.
        num_samples: Monte Carlo samples per observation.
        kl_weight: Multiplier for KL in the optimization objective.

    Returns:
        Updated global step count. Logged metrics describe the pre-update batch.

    Raises:
        ValueError: If the training loader is empty.
    """
    model.train()
    initial_step = global_step
    for inputs, *_ in loader:
        optimizer.zero_grad(set_to_none=True)
        metrics = compute_metrics(model, inputs, num_samples)
        loss = kl_weight * metrics.kl - metrics.ll if kl_weight else -metrics.ll
        loss.backward()
        optimizer.step()
        global_step += 1
        _write_metrics(
            metrics_stream,
            split="train",
            epoch=epoch,
            step=global_step,
            num_examples=inputs.shape[0],
            kl=metrics.kl.item(),
            ll=metrics.ll.item(),
            kl_weight=kl_weight,
        )
    if global_step == initial_step:
        raise ValueError("Training loader is empty.")
    return global_step


@torch.no_grad()
def evaluate(
    model: vae.VAE,
    loader: torch_data.DataLoader[tuple[torch.Tensor, ...]],
    *,
    num_samples: int,
) -> EvaluationMetrics:
    """Evaluate without autograd or updates, restoring the previous module modes.

    Args:
        model: Model to evaluate.
        loader: Test batches of observations and labels.
        num_samples: Monte Carlo samples per observation.

    Returns:
        Means weighted by example count, including a possibly shorter last batch.

    Raises:
        ValueError: If the test loader is empty.
    """
    modes = [(module, module.training) for module in model.modules()]
    model.eval()
    kl_sum = ll_sum = 0.0
    count = 0
    try:
        for inputs, *_ in loader:
            metrics = compute_metrics(model, inputs, num_samples)
            batch_size = inputs.shape[0]
            kl_sum += metrics.kl.item() * batch_size
            ll_sum += metrics.ll.item() * batch_size
            count += batch_size
        if count == 0:
            raise ValueError("Evaluation loader is empty.")
        return EvaluationMetrics(kl_sum / count, ll_sum / count, count)
    finally:
        for module, training in modes:
            module.training = training


def do_train(
    model: vae.VAE,
    dataset: data.Dataset,
    n_epochs: int,
    checkpoint_dir: pathlib.Path,
    checkpoint_every: int,
    metrics_file: pathlib.Path,
    *,
    num_samples: int = 100,
    learning_rate: float = 1e-3,
    kl_warmup_epochs: int = 0,
) -> None:
    """Train, evaluate each epoch, and save periodic model-only checkpoints.

    Args:
        model: VAE to optimize.
        dataset: Provider of training and test loaders.
        n_epochs: Number of epochs to run.
        checkpoint_dir: Parent directory for epoch-NNNNNN checkpoints.
        checkpoint_every: Number of epochs between checkpoints.
        metrics_file: New JSONL file; existing files are rejected.
        num_samples: Monte Carlo samples per observation.
        learning_rate: AdamW learning rate.
        kl_warmup_epochs: Epochs to ramp the training KL weight from zero to one.

    Raises:
        ValueError: If numeric training options are invalid.
        FileExistsError: If the metrics file or a planned checkpoint exists.
    """
    if min(n_epochs, checkpoint_every, num_samples) < 1:
        raise ValueError(
            "Epochs, checkpoint interval, and sample count must be positive."
        )
    if kl_warmup_epochs < 0:
        raise ValueError("kl_warmup_epochs must be nonnegative.")
    if not math.isfinite(learning_rate) or learning_rate <= 0:
        raise ValueError("learning_rate must be finite and positive.")
    for epoch in range(checkpoint_every, n_epochs + 1, checkpoint_every):
        path = checkpoint_dir / f"epoch-{epoch:06d}"
        if path.exists() or path.is_symlink():
            raise FileExistsError(f"Checkpoint already exists: {path}")
    optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate)
    train_loader = dataset.train_dataloader()
    validation = isinstance(dataset, embeddings.EmbeddingDataset)
    eval_loader = (
        dataset.validation_dataloader() if validation else dataset.test_dataloader()
    )
    eval_split = "validation" if validation else "test"
    metrics_file.parent.mkdir(parents=True, exist_ok=True)
    with metrics_file.open("x", encoding="utf-8") as stream:
        global_step = 0
        for epoch in range(1, n_epochs + 1):
            kl_weight = (
                min(1.0, (epoch - 1) / kl_warmup_epochs) if kl_warmup_epochs else 1.0
            )
            global_step = train_epoch(
                model,
                train_loader,
                optimizer,
                stream,
                epoch=epoch,
                global_step=global_step,
                num_samples=num_samples,
                kl_weight=kl_weight,
            )
            metrics = evaluate(model, eval_loader, num_samples=num_samples)
            _write_metrics(
                stream,
                split=eval_split,
                epoch=epoch,
                step=global_step,
                num_examples=metrics.num_examples,
                kl=metrics.kl,
                ll=metrics.ll,
            )
            logger.info(
                "Epoch %d/%d | %s KL %.5f | LL %.5f | ELBO %.5f",
                epoch,
                n_epochs,
                eval_split.capitalize(),
                metrics.kl,
                metrics.ll,
                metrics.elbo,
            )
            if epoch % checkpoint_every == 0:
                serialization.save_checkpoint(
                    model, checkpoint_dir / f"epoch-{epoch:06d}"
                )

        if validation:
            metrics = evaluate(
                model, dataset.test_dataloader(), num_samples=num_samples
            )
            _write_metrics(
                stream,
                split="test",
                epoch=n_epochs,
                step=global_step,
                num_examples=metrics.num_examples,
                kl=metrics.kl,
                ll=metrics.ll,
            )
            logger.info(
                "Final test | KL %.5f | LL %.5f | ELBO %.5f",
                metrics.kl,
                metrics.ll,
                metrics.elbo,
            )


def main() -> None:
    """Construct the configured VAE and dataset and run training."""
    logging.basicConfig(level=logging.INFO)
    args = parse_args()
    config = presets.CONFIG_REGISTRY[args.config]
    if args.seed is not None:
        torch.manual_seed(args.seed)
    model = vae.VAE(config)
    dataset = data.build_dataset(config.dataset)
    do_train(
        model,
        dataset,
        args.n_epochs,
        args.checkpoint_dir,
        args.checkpoint_every,
        args.metrics_file,
        num_samples=args.num_samples,
        learning_rate=args.learning_rate,
        kl_warmup_epochs=args.kl_warmup_epochs,
    )


if __name__ == "__main__":
    main()
