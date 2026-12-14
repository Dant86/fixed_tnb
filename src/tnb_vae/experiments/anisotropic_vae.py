"""Synthetic matched-model study for directional and Gaussian VAE posteriors."""

from __future__ import annotations

import math
from dataclasses import dataclass
from time import perf_counter

import torch
from scipy.special import roots_legendre
from torch import distributions, nn
from torch.nn.functional import normalize

from tnb_vae.distributions import (
    AnisotropicSphericalTNBBeta,
    SphericalTNBBeta,
    low_rank_gaussian,
)
from tnb_vae.distributions._spherical import log_surface_area
from tnb_vae.experiments.angular_gaussian import Gaussian, RadialQuadrature


@dataclass(frozen=True)
class Case:
    """Known teacher geometry, noise level, and decoder training mode."""

    spectrum: str
    orientation: str
    noise: float
    stage: str = "fixed"
    radius: bool = False

    @property
    def label(self) -> str:
        """Return a compact name for plots and paired comparisons."""
        signal = "weak" if self.noise >= 1 else "strong"
        radius = ", radius" if self.radius else ""
        return f"{self.spectrum}, {self.orientation}, {signal}{radius}"


@dataclass(frozen=True)
class Budget:
    """Training, measurement, and optional local refinement budgets."""

    steps: int
    batch: int
    draws: int
    checkpoints: int
    evaluation_draws: int
    refinement_steps: int
    refinement_points: int
    angular_eval_points: int


class Teacher(nn.Module):
    """Known observation map with controllable singular spectra and orientations."""

    scales: torch.Tensor
    permutation: torch.Tensor
    signs: torch.Tensor
    dct_cos: torch.Tensor
    dct_sin: torch.Tensor

    def __init__(self, dim: int, case: Case, seed: int, like: torch.Tensor) -> None:
        """Create trace-matched spectra and implicit orthogonal rotations."""
        super().__init__()
        self.dim = dim
        self.case = case
        n = dim - 1
        eigenvalues = torch.ones(n, dtype=like.dtype)
        spikes = max(1, min(4, n // 8))
        if case.spectrum == "stiff":
            eigenvalues[:spikes] = 16
        elif case.spectrum == "soft":
            eigenvalues[:spikes] = 1 / 16
        elif case.spectrum == "broad":
            eigenvalues = torch.linspace(
                -math.log(4), math.log(4), n, dtype=like.dtype
            ).exp()
        generator = torch.Generator().manual_seed(seed)
        perm = torch.randperm(n, generator=generator)
        permutation = torch.stack((perm, perm.roll(max(1, n // 2))))
        signs = 2 * torch.randint(2, (2, n), generator=generator) - 1
        phase = torch.arange(n, dtype=torch.float64) * math.pi / (2 * n)
        norm = torch.full_like(phase, 1 / math.sqrt(2 * n))
        norm[0] /= math.sqrt(2)
        self.register_buffer(
            "scales", (eigenvalues / eigenvalues.mean()).sqrt().to(like)
        )
        self.register_buffer("permutation", permutation.to(like.device))
        self.register_buffer("signs", signs.to(like))
        self.register_buffer("dct_cos", (phase.cos() * norm).to(like))
        self.register_buffer("dct_sin", (phase.sin() * norm).to(like))

    def _transform(self, v: torch.Tensor, branch: int) -> torch.Tensor:
        # Signed permutation followed by an orthonormal DCT-II. An even
        # extension keeps the rotation implicit for arbitrary tangent sizes.
        v = v[..., self.permutation[branch]] * self.signs[branch]
        extended = torch.cat((v, v.flip(-1)), dim=-1)
        coefficients = torch.fft.rfft(extended)[..., : v.shape[-1]]
        return coefficients.real * self.dct_cos + coefficients.imag * self.dct_sin

    def forward(self, feature: torch.Tensor) -> torch.Tensor:
        """Map scaled directions and a standardized radial feature to observations."""
        axis, tangent, radius = feature[..., :1], feature[..., 1:-1], feature[..., -1:]
        if self.case.orientation == "aligned":
            mapped = self.scales * tangent
        else:
            first = self.scales * self._transform(tangent, 0)
            mapped = first
            if self.case.orientation == "varying":
                gate = (2 * axis).sigmoid()
                second = self.scales * self._transform(tangent, 1)
                # Normalize the mixture's typical energy under independent branches.
                mapped = ((1 - gate) * first + gate * second) / (
                    (1 - gate).square() + gate.square()
                ).sqrt()
        radial_observation = (
            2 * radius if self.case.radius else torch.zeros_like(radius)
        )
        return torch.cat((axis, mapped, radial_observation), dim=-1)

    def observations(self, count: int, seed: int) -> torch.Tensor:
        """Draw reproducible data from a standard-Gaussian latent and this teacher."""
        generator = torch.Generator().manual_seed(seed)
        z = torch.randn(count, self.dim, generator=generator, dtype=self.scales.dtype)
        noise = torch.randn(count, self.dim + 1, generator=generator, dtype=z.dtype)
        return self(
            features(z.to(self.scales), radial=True)
        ) + self.case.noise * noise.to(self.scales)


def features(z: torch.Tensor, radial: bool) -> torch.Tensor:
    """Expose direction and optionally the centered radius to the decoder."""
    d = z.shape[-1]
    direction = math.sqrt(d) * normalize(z, dim=-1)
    if radial:
        radius = math.sqrt(2) * (z.norm(dim=-1, keepdim=True) - math.sqrt(d - 0.5))
    else:
        radius = torch.zeros_like(z[..., :1])
    return torch.cat((direction, radius), dim=-1)


FAMILIES = (
    "STNB isotropic",
    "STNB diagonal",
    "STNB precision",
    "Gaussian diagonal",
    "Gaussian precision",
    "Gaussian covariance",
    "Projected diagonal",
    "Projected precision",
    "Gaussian radial",
)
Posterior = Gaussian | distributions.Distribution


class Encoder(nn.Module):
    """Use a common encoder trunk and a family-specific final projection."""

    def __init__(self, dim: int, rank: int, family: str, hidden: int) -> None:
        """Initialize posterior heads with a mild directional bias and small factors."""
        super().__init__()
        self.family = family
        self.dim = dim
        self.rank = rank
        widths = {
            "STNB isotropic": 2,
            "STNB diagonal": 2 + dim - 1,
            "STNB precision": 2 + (dim - 1) * rank,
            "Gaussian diagonal": dim,
            "Gaussian precision": 1 + dim * rank,
            "Gaussian covariance": dim + dim * rank,
            "Projected diagonal": dim,
            "Projected precision": 1 + dim * rank,
            "Gaussian radial": 1 + dim * rank,
        }
        self.trunk = nn.Sequential(
            nn.Linear(dim + 1, hidden), nn.SiLU(), nn.Linear(hidden, hidden), nn.SiLU()
        )
        self.head = nn.Linear(hidden, dim + widths[family])
        nn.init.normal_(self.head.weight, std=0.02 / math.sqrt(hidden))
        nn.init.zeros_(self.head.bias)
        with torch.no_grad():
            self.head.bias[0] = (
                0.25 if family.startswith("STNB") else 0.2 * math.sqrt(dim)
            )
            if family.startswith("STNB"):
                self.head.bias[dim] = 0.4
                self.head.bias[dim + 1] = -2.5

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Produce unconstrained posterior parameters."""
        return self.head(self.trunk(x))

    def posterior(self, raw: torch.Tensor) -> Posterior:
        """Convert the head outputs to a PyTorch-style reparameterizable posterior."""
        dim = self.dim
        loc, extras = raw[..., :dim], raw[..., dim:]
        if self.family.startswith("STNB"):
            mu = normalize(loc, dim=-1)
            eps = torch.finfo(raw.dtype).eps
            p = extras[..., 0].sigmoid().clamp(eps, 1 - eps)
            q = extras[..., 1].sigmoid().clamp(max=1 - eps)
            if self.family == "STNB isotropic":
                return SphericalTNBBeta(p, q, mu, validate_args=False)
            if self.family == "STNB diagonal":
                return AnisotropicSphericalTNBBeta(
                    p, q, mu, diagonal=extras[..., 2:].clamp(-8, 8), validate_args=False
                )
            factor = extras[..., 2:].unflatten(-1, (dim - 1, self.rank))
            return AnisotropicSphericalTNBBeta(
                p, q, mu, low_rank=factor, validate_args=False
            )

        if self.family in ("Gaussian diagonal", "Projected diagonal"):
            return Gaussian(loc, extras.clamp(-7, 5).exp())
        if self.family == "Gaussian covariance":
            scale = extras[..., :dim].clamp(-7, 5).exp()
            factor = extras[..., dim:].unflatten(-1, (dim, self.rank))
            return low_rank_gaussian(loc, scale, factor, validate_args=False)
        scale = extras[..., :1].clamp(-7, 5).exp()
        factor = extras[..., 1:].unflatten(-1, (dim, self.rank))
        return Gaussian(loc, scale, factor)


@dataclass
class Draws:
    """Per-draw reconstruction and prior ratios, plus the ELBO KL term."""

    reconstruction: torch.Tensor
    log_ratio: torch.Tensor
    kl: torch.Tensor
    z: torch.Tensor


def estimate(
    encoder: Encoder,
    decoder: nn.Module,
    raw: torch.Tensor,
    x: torch.Tensor,
    noise: float,
    draws: int,
    quadrature: RadialQuadrature,
) -> Draws:
    """Evaluate a matched angular or Euclidean ELBO with the correct prior."""
    posterior = encoder.posterior(raw)
    z = posterior.rsample((draws,))
    u = normalize(z, dim=-1)
    mean = decoder(features(z, radial=encoder.family == "Gaussian radial"))
    reconstruction = -0.5 * ((x - mean) / noise).square().sum(-1)
    reconstruction = reconstruction - x.shape[-1] * math.log(
        noise * math.sqrt(2 * math.pi)
    )
    if encoder.family.startswith("Projected"):
        assert isinstance(posterior, Gaussian)
        log_ratio = posterior.angular_log_prob(u, quadrature) + log_surface_area(
            encoder.dim
        )
        kl = log_ratio.mean(0)
    elif encoder.family.startswith("STNB"):
        log_ratio = posterior.log_prob(z) + log_surface_area(encoder.dim)
        kl = log_ratio.mean(0)
    else:
        log_prior = -0.5 * (z.square() + math.log(2 * math.pi)).sum(-1)
        log_ratio = posterior.log_prob(z) - log_prior
        if isinstance(posterior, Gaussian):
            kl = posterior.kl_to_standard_normal()
        else:
            assert isinstance(posterior, distributions.LowRankMultivariateNormal)
            prior_cross_entropy = 0.5 * (
                posterior.mean.square() + posterior.variance + math.log(2 * math.pi)
            ).sum(-1)
            kl = prior_cross_entropy - posterior.entropy()
    return Draws(reconstruction, log_ratio, kl, z)


def _sync(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    elif device.type == "mps":
        torch.mps.synchronize()


def _logmeanexp(x: torch.Tensor) -> torch.Tensor:
    return x.logsumexp(0) - math.log(x.shape[0])


@torch.no_grad()
def evaluate(
    encoder: Encoder,
    decoder: nn.Module,
    x: torch.Tensor,
    noise: float,
    draws: int,
    quadrature: RadialQuadrature,
    batch_size: int,
) -> dict[str, float]:
    """Report held-out bounds, components, and importance-weight diagnostics."""
    sums = dict(
        elbo=0.0,
        reconstruction=0.0,
        kl=0.0,
        iwelbo=0.0,
        ess_fraction=0.0,
        weight_variance=0.0,
    )
    for batch in x.split(batch_size):
        vals = estimate(
            encoder, decoder, encoder(batch), batch, noise, draws, quadrature
        )
        weight = vals.reconstruction - vals.log_ratio
        reconstruction = vals.reconstruction.mean(0)
        sums["elbo"] += (reconstruction - vals.kl).sum().item()
        sums["reconstruction"] += reconstruction.sum().item()
        sums["kl"] += vals.kl.sum().item()
        sums["iwelbo"] += _logmeanexp(weight).sum().item()
        normalized = weight.softmax(dim=0)
        sums["ess_fraction"] += (1 / (draws * normalized.square().sum(0))).sum().item()
        sums["weight_variance"] += weight.var(0, unbiased=False).sum().item()
    return {key: value / len(x) for key, value in sums.items()}


@torch.no_grad()
def _radial_penalty(
    encoder: Encoder, x: torch.Tensor, draws: int, quadrature: RadialQuadrature
) -> float:
    if encoder.family not in ("Gaussian diagonal", "Gaussian precision") or not len(x):
        return math.nan
    posterior = encoder.posterior(encoder(x))
    assert isinstance(posterior, Gaussian)
    u = normalize(posterior.rsample((draws,)), dim=-1)
    angular_kl = (
        posterior.angular_log_prob(u, quadrature) + log_surface_area(encoder.dim)
    ).mean(0)
    # Analytic ambient KL minus an independently evaluable angular KL.
    return (posterior.kl_to_standard_normal() - angular_kl).mean().item()


def _refine(
    encoder: Encoder,
    decoder: nn.Module,
    x: torch.Tensor,
    noise: float,
    budget: Budget,
    quadrature: RadialQuadrature,
    seed: int,
) -> float:
    if not budget.refinement_steps or not len(x):
        return math.nan
    initial = encoder(x).detach()
    raw = initial.clone().requires_grad_()
    optimizer = torch.optim.Adam([raw], lr=0.025)
    # Only the per-example variational parameters receive gradients.
    for _ in range(budget.refinement_steps):
        vals = estimate(encoder, decoder, raw, x, noise, budget.draws, quadrature)
        loss = (vals.kl - vals.reconstruction.mean(0)).mean()
        optimizer.zero_grad()
        raw.grad = torch.autograd.grad(loss, raw)[0]
        optimizer.step()

    with torch.no_grad():
        values = []
        for params in (initial, raw):
            torch.manual_seed(seed)
            vals = estimate(
                encoder, decoder, params, x, noise, budget.evaluation_draws, quadrature
            )
            values.append((vals.reconstruction.mean(0) - vals.kl).mean().item())
    return values[1] - values[0]


def fit(
    teacher: Teacher,
    splits: tuple[torch.Tensor, torch.Tensor, torch.Tensor],
    family: str,
    rank: int,
    seed: int,
    budget: Budget,
    hidden: int,
) -> tuple[dict[str, float], list[dict[str, float]]]:
    """Fit one posterior head, recording validation timing and final test metrics."""
    train, validation, test = splits
    torch.manual_seed(seed)
    sample_stream = torch.Generator().manual_seed(seed + 10_000)
    dim = teacher.dim
    case = teacher.case
    decoder: nn.Module = teacher
    if case.stage == "joint":
        decoder = nn.Sequential(
            nn.Linear(dim + 1, hidden),
            nn.SiLU(),
            nn.Linear(hidden, hidden),
            nn.SiLU(),
            nn.Linear(hidden, dim + 1),
        ).to(train)
    encoder = Encoder(dim, rank, family, hidden).to(train)
    optimizer = torch.optim.Adam(
        [*encoder.parameters(), *decoder.parameters()], lr=0.003
    )
    train_quad = RadialQuadrature(64, train)
    eval_quad = RadialQuadrature(96, train)
    validation_draws = min(budget.evaluation_draws, 16)
    device = train.device
    checkpoints = {
        round(budget.steps * i / budget.checkpoints)
        for i in range(1, budget.checkpoints + 1)
    }
    history = []
    elapsed = 0.0
    peak = math.nan
    start = perf_counter()
    for step in range(budget.steps + 1):
        if step in checkpoints or step == 0:
            if step:
                _sync(device)
                elapsed += perf_counter() - start
                if device.type == "cuda":
                    memory = torch.cuda.max_memory_allocated(device) / 1024**2
                    peak = memory if math.isnan(peak) else max(peak, memory)
            # Evaluation uses a fixed RNG stream; restore the training stream.
            devices = [train.get_device()] if device.type == "cuda" else []
            with torch.random.fork_rng(devices=devices):
                torch.manual_seed(seed + 20_000)
                stats = evaluate(
                    encoder,
                    decoder,
                    validation,
                    case.noise,
                    validation_draws,
                    eval_quad,
                    budget.batch,
                )
            history.append(dict(step=step, seconds=elapsed, **stats))
            _sync(device)
            if device.type == "cuda":
                torch.cuda.reset_peak_memory_stats(device)
            start = perf_counter()
        if step == budget.steps:
            break
        batch = train[
            torch.randint(len(train), (budget.batch,), generator=sample_stream)
        ]
        vals = estimate(
            encoder,
            decoder,
            encoder(batch),
            batch,
            case.noise,
            budget.draws,
            train_quad,
        )
        loss = (vals.kl - vals.reconstruction.mean(0)).mean()
        optimizer.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(encoder.parameters(), max_norm=20.0)
        optimizer.step()

    torch.manual_seed(seed + 30_000)
    final = evaluate(
        encoder,
        decoder,
        test,
        case.noise,
        budget.evaluation_draws,
        eval_quad,
        budget.batch,
    )
    final.update(
        fit_seconds=elapsed,
        training_peak_mib=peak,
        encoder_parameters=float(sum(param.numel() for param in encoder.parameters())),
        head_parameters=float(
            sum(param.numel() for param in encoder.head.parameters())
        ),
        decoder_parameters=float(sum(param.numel() for param in decoder.parameters())),
        radial_penalty=_radial_penalty(
            encoder,
            test[: budget.angular_eval_points],
            budget.evaluation_draws,
            eval_quad,
        ),
        refinement_gain=_refine(
            encoder,
            decoder,
            test[: budget.refinement_points],
            case.noise,
            budget,
            eval_quad,
            seed + 40_000,
        ),
    )
    if not all(
        math.isfinite(final[key]) for key in ("elbo", "kl", "reconstruction", "iwelbo")
    ):
        raise FloatingPointError(
            f"Nonfinite evaluation for {dim=}, {case=}, {family=}."
        )
    return final, history


@torch.no_grad()
def s2_log_evidence(teacher: Teacher, x: torch.Tensor, order: int) -> torch.Tensor:
    """Integrate the known directional target on the two-sphere."""
    heights, weights = roots_legendre(order)
    t = x.new_tensor(heights)[:, None]
    azimuth = torch.arange(2 * order, dtype=x.dtype, device=x.device) * math.pi / order
    radius = (1 - t.square()).sqrt()
    u = torch.stack(
        (t.expand(-1, 2 * order), radius * azimuth.cos(), radius * azimuth.sin()),
        dim=-1,
    )
    means = teacher(features(u, radial=False)).reshape(-1, 1, x.shape[-1])
    log_likelihood = -0.5 * ((x - means) / teacher.case.noise).square().sum(-1)
    log_likelihood = log_likelihood - x.shape[-1] * math.log(
        teacher.case.noise * math.sqrt(2 * math.pi)
    )
    log_weights = (x.new_tensor(weights)[:, None] / (4 * order)).expand(-1, 2 * order)
    return (log_likelihood + log_weights.reshape(-1, 1).log()).logsumexp(0)
