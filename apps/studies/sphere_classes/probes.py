"""Ridge probes for recovering teacher latents from posterior means."""

import torch


def _r2(targets: torch.Tensor, predictions: torch.Tensor) -> float | None:
    residual = (targets - predictions).square().sum()
    total = (targets - targets.mean(dim=0)).square().sum()
    return 1 - (residual / total).item() if total > 0 else None


def ridge_probe_metrics(
    train_means: torch.Tensor,
    train_latents: torch.Tensor,
    test_means: torch.Tensor,
    test_latents: torch.Tensor,
    ridge: float,
) -> dict[str, float | int | None]:
    """Fit linear and RBF ridge on training rows and score held-out teacher latents."""
    train_means, test_means = train_means.double(), test_means.double()
    train_latents, test_latents = train_latents.double(), test_latents.double()

    center = train_means.mean(dim=0)
    features = train_means - center
    scale = features.square().sum(dim=-1).mean().sqrt().clamp_min(1e-12)
    train = features / scale
    test = (test_means - center) / scale
    latent_center = train_latents.mean(dim=0)
    targets = train_latents - latent_center

    gram = train.mT @ train
    gram.diagonal().add_(ridge)
    coefficients = torch.linalg.solve(gram, train.mT @ targets)
    linear_predictions = test @ coefficients + latent_center

    distances = torch.cdist(train, train).square()
    distances.fill_diagonal_(0)
    nonzero = distances[distances > 0]
    bandwidth_sq = nonzero.median().item() if nonzero.numel() else 1.0
    kernel = (-distances / (2 * bandwidth_sq)).exp()
    # Center the kernel with training statistics to leave the intercept unpenalized.
    kernel_mean = kernel.mean(dim=0)
    kernel_grand_mean = kernel_mean.mean()
    kernel = kernel - kernel_mean - kernel_mean[:, None] + kernel_grand_mean
    kernel.diagonal().add_(ridge)
    dual = torch.cholesky_solve(targets, torch.linalg.cholesky(kernel))

    test_kernel = (-torch.cdist(test, train).square() / (2 * bandwidth_sq)).exp()
    test_kernel = (
        test_kernel
        - test_kernel.mean(dim=-1, keepdim=True)
        - kernel_mean
        + kernel_grand_mean
    )
    kernel_predictions = test_kernel @ dual + latent_center

    return {
        "linear_r2": _r2(test_latents, linear_predictions),
        "kernel_r2": _r2(test_latents, kernel_predictions),
        "n_train": len(train),
        "n_test": len(test),
    }
