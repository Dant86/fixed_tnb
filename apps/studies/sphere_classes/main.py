"""Train paired Gaussian and STNB VAEs on a labeled synthetic spherical mixture."""

import argparse
import math
import os
import tempfile
from pathlib import Path

import torch

from apps.studies.sphere_classes.dataset import generate_spherical_prior_data
from apps.studies.sphere_classes.mixture import make_vmf_config
from apps.studies.sphere_classes.probes import ridge_probe_metrics
from tnb_vae.distributions import AnisotropicSphericalTNBBeta
from tnb_vae.distributions._spherical import log_surface_area
from tnb_vae.models import ProbabilisticModel, build_prob_model
from tnb_vae.models.backbones.shallow_mlp import ShallowMLPDescriptor
from tnb_vae.models.prob_models.anisotropic_gaussian import (
    AnisotropicGaussianDescriptor,
)
from tnb_vae.models.prob_models.anisotropic_stnb import (
    AnisotropicSphericalTNBBetaDescriptor,
)
from tnb_vae.models.prob_models.gaussian import GaussianDescriptor


def _positive_int(value: str) -> int:
    parsed = int(value)
    if parsed < 1:
        raise argparse.ArgumentTypeError("Must be a positive integer.")
    return parsed


def _positive_float(value: str) -> float:
    parsed = float(value)
    if not math.isfinite(parsed) or parsed <= 0:
        raise argparse.ArgumentTypeError("Must be finite and positive.")
    return parsed


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True, help="Output .pt file.")
    data = parser.add_argument_group("synthetic data")
    data.add_argument("--latent-dim", type=_positive_int, default=3)
    data.add_argument(
        "--observed-dim", type=_positive_int, help="Defaults to latent dim."
    )
    data.add_argument("--n-classes", type=_positive_int, default=6)
    data.add_argument(
        "--class-layout", choices=("signed", "orthogonal"), default="signed"
    )
    data.add_argument(
        "--kappa", type=_positive_float, default=5, help="Map condition number."
    )
    data.add_argument(
        "--imbalance", type=_positive_float, default=1, help="Max/min class weight."
    )
    data.add_argument(
        "--overlap",
        type=_positive_float,
        default=0.10,
        help="Mean 45-degree cap spill.",
    )
    data.add_argument(
        "--tau-ratio",
        type=_positive_float,
        default=1,
        help="Max/min vMF concentration.",
    )
    data.add_argument("--train-size", type=_positive_int, default=10_000)
    data.add_argument("--test-size", type=_positive_int, default=2_000)
    data.add_argument("--data-seed", type=int, default=42)
    train = parser.add_argument_group("training and sampling")
    train.add_argument("--epochs", type=_positive_int, default=100)
    train.add_argument("--batch-size", type=_positive_int, default=512)
    train.add_argument("--hidden-dim", type=_positive_int, default=64)
    train.add_argument("--train-draws", type=_positive_int, default=32)
    train.add_argument("--posterior-draws", type=_positive_int, default=128)
    train.add_argument("--eval-draws", type=_positive_int, default=64)
    train.add_argument("--learning-rate", type=_positive_float, default=1e-3)
    train.add_argument(
        "--seed", type=int, default=0, help="Training initialization and sampling seed."
    )
    train.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")

    probe = parser.add_argument_group("ridge probes")
    probe.add_argument(
        "--probe-train-size",
        type=_positive_int,
        default=2048,
        help="Maximum number of shared training examples used to fit both probes.",
    )
    probe.add_argument("--probe-ridge", type=_positive_float, default=0.01)

    args = parser.parse_args()
    args.observed_dim = args.observed_dim or args.latent_dim
    if min(args.kappa, args.imbalance, args.tau_ratio) < 1:
        parser.error("kappa, imbalance, and tau-ratio must be at least one.")
    if args.device == "cuda" and not torch.cuda.is_available():
        parser.error("--device cuda requires a visible CUDA GPU.")
    if args.output.exists():
        parser.error(f"Output already exists: {args.output}")
    return args


def _batch_terms(
    encoder: ProbabilisticModel,
    decoder: ProbabilisticModel,
    batch: torch.Tensor,
    draws: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    posterior = encoder(batch)
    z = posterior.rsample((draws,))
    nll = -decoder(z).log_prob(batch).sum(dim=-1).mean()
    if isinstance(posterior, AnisotropicSphericalTNBBeta):
        kl = posterior.log_prob(z).mean() + log_surface_area(posterior.event_shape[-1])
    else:
        cross_entropy = 0.5 * (
            posterior.mean.square() + posterior.variance + math.log(2 * math.pi)
        ).sum(dim=-1)
        kl = (cross_entropy - posterior.entropy()).mean()
    return nll, kl


@torch.no_grad()
def _held_out_metrics(
    encoder: ProbabilisticModel,
    decoder: ProbabilisticModel,
    observations: torch.Tensor,
    args: argparse.Namespace,
) -> tuple[float, float]:
    device = observations.device
    devices = [device] if device.type == "cuda" else []
    totals = observations.new_zeros(2)
    # Use the same evaluation seed at each epoch and restore the training RNG.
    with torch.random.fork_rng(devices=devices):
        cpu_rng = torch.Generator().manual_seed(args.seed)
        torch.random.set_rng_state(cpu_rng.get_state())
        if device.type == "cuda":
            with torch.cuda.device(device):
                torch.cuda.manual_seed(args.seed)
        for batch in observations.split(args.batch_size):
            terms = _batch_terms(encoder, decoder, batch, args.eval_draws)
            totals.add_(torch.stack(terms), alpha=len(batch))
    nll, kl = (totals / len(observations)).tolist()
    if not (math.isfinite(nll) and math.isfinite(kl)):
        raise FloatingPointError("Nonfinite held-out objective.")
    return nll, kl


def _fit(
    family: str,
    observations: torch.Tensor,
    held_out: torch.Tensor,
    args: argparse.Namespace,
) -> tuple[ProbabilisticModel, list[dict[str, int | float]]]:
    torch.manual_seed(args.seed)
    device = observations.device
    encoder_backbone = ShallowMLPDescriptor(args.observed_dim, args.hidden_dim)
    decoder_backbone = ShallowMLPDescriptor(args.latent_dim, args.hidden_dim)
    # Build the decoder first so both fits start with the same decoder weights.
    decoder = build_prob_model(
        GaussianDescriptor(
            decoder_backbone, args.observed_dim, scale=1 / math.sqrt(args.observed_dim)
        )
    ).to(device)
    descriptor = (
        AnisotropicGaussianDescriptor(encoder_backbone, args.latent_dim)
        if family == "gaussian"
        else AnisotropicSphericalTNBBetaDescriptor(encoder_backbone, args.latent_dim)
    )
    encoder = build_prob_model(descriptor).to(device)
    optimizer = torch.optim.AdamW(
        [*encoder.parameters(), *decoder.parameters()], lr=args.learning_rate
    )
    # Use the same batch order in both fits despite different posterior samplers.
    order_rng = torch.Generator(device=device).manual_seed(args.seed)
    n_examples = len(observations)
    history: list[dict[str, int | float]] = []

    for epoch in range(1, args.epochs + 1):
        totals = observations.new_zeros(2)
        order = torch.randperm(n_examples, generator=order_rng, device=device)
        for indices in order.split(args.batch_size):
            batch = observations.index_select(0, indices)
            optimizer.zero_grad(set_to_none=True)
            nll, kl = _batch_terms(encoder, decoder, batch, args.train_draws)
            (nll + kl).backward()
            optimizer.step()
            totals.add_(torch.stack((nll.detach(), kl.detach())), alpha=len(batch))

        nll_mean, kl_mean = (totals / n_examples).tolist()
        if not (math.isfinite(nll_mean) and math.isfinite(kl_mean)):
            raise FloatingPointError(f"Nonfinite {family} objective at epoch {epoch}.")
        if epoch in (1, args.epochs) or epoch % 10 == 0:
            print(
                f"{family} epoch {epoch}: NLL={nll_mean:.4f} KL={kl_mean:.4f}",
                flush=True,
            )
        if epoch % 10 == 0 or epoch == args.epochs:
            nll, kl = _held_out_metrics(encoder.eval(), decoder.eval(), held_out, args)
            history.append({"epoch": epoch, "nll": nll, "kl": kl, "elbo": -(nll + kl)})
            print(
                f"{family} held-out epoch {epoch}: NLL={nll:.4f} KL={kl:.4f}",
                flush=True,
            )
            encoder.train()
            decoder.train()
    return encoder.eval(), history


@torch.no_grad()
def _sample_posterior(
    encoder: ProbabilisticModel,
    observations: torch.Tensor,
    device: torch.device,
    args: argparse.Namespace,
) -> torch.Tensor:
    samples = observations.new_empty(
        (len(observations), args.posterior_draws, args.latent_dim)
    )
    for start in range(0, len(observations), args.batch_size):
        stop = min(start + args.batch_size, len(observations))
        posterior = encoder(observations[start:stop].to(device))
        draws = posterior.sample((args.posterior_draws,))
        samples[start:stop] = draws.movedim(0, 1).cpu()
    if not torch.isfinite(samples).all():
        raise FloatingPointError("Nonfinite posterior samples.")
    return samples


def _write_result(output: Path, payload: dict[str, object]) -> None:
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(
        dir=output.parent, prefix=".sphere-", delete=False
    ) as handle:
        temporary = Path(handle.name)
        try:
            torch.save(payload, handle)
            handle.close()
            # Publish only a complete file, with exclusive creation of the output path.
            os.link(temporary, output)
        finally:
            temporary.unlink(missing_ok=True)


def main() -> None:
    """Generate a shared dataset, fit both VAEs, and save aligned held-out samples."""
    args = _parse_args()
    try:
        mixture = make_vmf_config(
            latent_dim=args.latent_dim,
            n_classes=args.n_classes,
            class_layout=args.class_layout,
            imbalance=args.imbalance,
            overlap=args.overlap,
            tau_ratio=args.tau_ratio,
            seed=args.data_seed,
        )
    except ValueError as error:
        raise SystemExit(str(error)) from error

    torch.manual_seed(args.data_seed)
    data = generate_spherical_prior_data(
        mixture,
        args.train_size,
        args.test_size,
        args.latent_dim,
        args.observed_dim,
        args.kappa,
    )
    device_name = args.device
    if device_name == "auto":
        device_name = "cuda" if torch.cuda.is_available() else "cpu"
    device = torch.device(device_name)
    observed_train = data.train.observed.to(device)
    observed_test = data.test.observed.to(device)
    probe_rng = torch.Generator().manual_seed(args.data_seed)
    probe_indices = torch.randperm(len(data.train.observed), generator=probe_rng)[
        : args.probe_train_size
    ]
    posterior_samples = {}
    held_out_metrics = {}
    probe_metrics = {}
    for family in ("gaussian", "stnb"):
        encoder, held_out_metrics[family] = _fit(
            family, observed_train, observed_test, args
        )
        torch.manual_seed(args.seed)
        samples = _sample_posterior(encoder, data.test.observed, device, args)
        posterior_samples[family] = samples
        train_means = _sample_posterior(
            encoder, data.train.observed[probe_indices], device, args
        ).mean(dim=1)
        probe_metrics[family] = ridge_probe_metrics(
            train_means,
            data.train.latents[probe_indices],
            samples.mean(dim=1),
            data.test.latents,
            args.probe_ridge,
        )
        del encoder

    _write_result(
        args.output,
        {
            "settings": {
                **vars(args),
                "output": str(args.output),
                "device": device_name,
            },
            "mixture": {
                "class_prior": mixture.class_prior,
                "taus": mixture.taus,
                "mus": mixture.mus,
            },
            "held_out": {
                "observed": data.test.observed.clone(),
                "latents": data.test.latents.clone(),
                "classes": data.test.classes.clone(),
            },
            "posterior_samples": posterior_samples,
            "held_out_metrics": held_out_metrics,
            "probe_metrics": probe_metrics,
        },
    )
    print(f"Wrote {args.output}", flush=True)


if __name__ == "__main__":
    main()
