# tnb-vae

Descriptor-driven probabilistic models for spherical variational autoencoders.
Python 3.12 or later is required.

## Setup and checks

```sh
uv sync --group dev
uv run pytest
uv run ruff check
uv run ruff format --check
uv run pyright
```

Ruff checks Google-style docstrings, import ordering, and common Python issues.
Pyright uses standard mode. Both check `src/`, `tests/`, and the MNIST ingestion
script, plus the training script. Other apps and notebooks are outside these checks.

## Prepare MNIST once

```sh
uv run python -m apps.data_ingestion.mnist.ingest_mnist \
  --output-dir data/mnist --download --seed 0
```

Raw files live in `data/mnist/raw`. Ingestion divides uint8 pixel intensities by
255 and draws one Bernoulli sample per pixel using a dedicated CPU generator.
It saves `train.pt` and `test.pt`, each a dictionary containing:

- `images`: binary float32 tensor of shape `[N, 784]`.
- `labels`: int64 tensor of shape `[N]`.
- `seed`: the seed used for this split.

The training split uses the requested seed (default 0); the test split uses
`(seed + 1) % 2**63`. Re-running with the same raw data, seed, and PyTorch version
reproduces the tensor values. Re-running overwrites the prepared files. Without
`--download`, preprocessing uses already downloaded raw files. Existing downloads
from the old ingestion layout must be moved into the new raw layout or downloaded
again.

Dataset loaders read the saved tensors once and batch them in stored order. They
perform no image conversion, flattening, or random sampling. No download is
required to run the tests.

## Configure and build

```python
import dataclasses
import pathlib

from tnb_vae import presets, vae
from tnb_vae.data import factory as data_factory
from tnb_vae.data import mnist

preset = presets.CONFIG_REGISTRY["mnist_vae"]
experiment = dataclasses.replace(
    preset,
    dataset=mnist.MNISTDescriptor(pathlib.Path("data/mnist"), batch_size=128),
)
presets.CONFIG_REGISTRY.register("mnist_batch128", experiment)
model = vae.VAE(experiment)
dataset = data_factory.build_dataset(experiment.dataset)
images, labels = next(iter(dataset.train_dataloader()))
latent = model.encode(images).rsample()
reconstruction = model.decode(latent)
```

Each concrete backbone or probabilistic model lives beside its frozen descriptor
in `models/backbones/` or `models/prob_models/`. A probabilistic descriptor nests
its backbone descriptor; head input widths are inferred. Factories create fresh
modules, including registered backbone and head parameters. Modules support normal
PyTorch optimizers, device/dtype movement, and state dictionaries.

`VAEConfig` contains only `posterior`, `likelihood`, and `dataset` descriptors.
The registry stores named config **instances**, rejects duplicate names, and does
not allocate models or load data. Use `dataclasses.replace` to derive a new preset.
Bernoulli distributions retain elementwise log probabilities; callers choose the
reconstruction reduction.

`VAEConfig` now lives alongside `VAE` in `tnb_vae.vae`. Named config instances
live in `tnb_vae.presets`; the old `tnb_vae.config` module has been removed.
The training script uses this registry and the VAE/checkpoint APIs.

## Save and load a VAE

```python
from tnb_vae import presets, serialization, vae

model = vae.VAE(presets.CONFIG_REGISTRY["mnist_vae"])
# Train using model.parameters(), model.encode(), and model.decode().
serialization.save_checkpoint(model, "checkpoints/epoch-001")
restored = serialization.load_checkpoint("checkpoints/epoch-001", device="cpu")
restored.eval()
```

The VAE registers both probabilistic modules and validates matching latent
widths. It retains the dataset descriptor without opening any dataset files.
`model(inputs, sample_shape=(10,))` encodes, draws reparameterized samples, and
returns their conditional likelihood distribution. This requires a posterior
that supports reparameterized sampling. ELBO reductions and prior assumptions
remain the training code's responsibility.

`serialization/checkpoint.py` implements the free save/load functions, exposed
through `serialization/__init__.py` via `__all__`. Its
`config_codec.py` encodes and validates known descriptor types without importing
arbitrary classes. Each checkpoint directory contains:

- `config.json`: format version 1 and the full nested descriptor configuration.
- `weights.pt`: a CPU tensor state dictionary, read with `weights_only=True`.

Loading constructs a new VAE independently of the preset registry, strictly
restores keys and shapes, preserves each tensor's dtype, and moves it to the
requested device. Dataset paths are preserved literally, not resolved relative
to the checkpoint directory. The returned model starts in training mode; call
`eval()` for inference. Loading does not require the original dataset to exist.

These are model-only checkpoints: optimizer state, random state, train/eval mode,
and training progress are not stored. They do not provide exact training resume.
Save to a fresh directory each time. Existing destinations, including empty
directories, are rejected. Files are written in a temporary sibling directory
and the completed directory is renamed into place; failed writes are cleaned
up. Concurrent saves to the same destination are unsupported.


## Train and collect metrics

```sh
uv run python -m apps.training.train_main \
  --config mnist_vae \
  --num-epochs 100 \
  --num-samples 100 \
  --learning-rate 0.001 \
  --checkpoint-every 5 \
  --checkpoint-dir checkpoints/run-001 \
  --metrics-file metrics/run-001.jsonl
```

The current objective requires a spherical TNBBeta posterior and a uniform
spherical prior. Reconstruction log probabilities are summed over features and
averaged over Monte Carlo draws and observations. `--num-samples` defaults to
100 to preserve the prototype's behavior; smaller values reduce compute.

Each completed optimizer update writes a `train` record with the pre-update
minibatch means. Each epoch writes one `test` record with example-weighted
means across the entire test loader, including the shorter final batch:

```json
{"split": "train", "epoch": 1, "step": 1, "num_examples": 100, "kl": 0.5, "ll": -140.0, "elbo": -140.5, "loss": 140.5}
{"split": "test", "epoch": 1, "step": 600, "num_examples": 10000, "kl": 0.4, "ll": -130.0, "elbo": -130.4, "loss": 130.4}
```

Epochs and steps are one-based. `step` counts optimizer updates globally; test
records use the most recent training step. `num_examples` is the batch size for
train records and total evaluated examples for test records. LL is the Monte
Carlo estimate of expected conditional log likelihood, not marginal likelihood.

Metrics stream directly to JSONL and flush after each record. The output path
is required and must not already exist; use a separate file for each run.
Evaluation runs every epoch under `torch.no_grad()` with the model in eval mode;
it leaves parameters and existing gradients unchanged and restores module modes.
Training explicitly switches back to train mode. Empty loaders and nonfinite
metrics produce errors rather than misleading averages or invalid JSON.

Checkpoints are saved every requested interval into `epoch-000005`,
`epoch-000010`, etc. beneath the specified parent. Existing checkpoint paths are
rejected before training. These remain model-only checkpoints; this script does
not implement exact training resume.

## Train on multilingual sentence embeddings

Ingestion prepares frozen 768-dimensional XLM-R base vectors for aligned
English, Spanish, and Arabic sentences in FLORES-200. It averages non-special
tokens, fits feature normalization on training rows, and writes the exact encoder
revision and split settings to a manifest. The development split is partitioned
by source article, with public devtest held out. Each batch contains vectors,
language IDs, and matching content IDs. Only the vectors enter the VAE objective.

```sh
uv sync --extra language
mkdir -p data/language-source
curl -fL https://dl.fbaipublicfiles.com/nllb/flores200_dataset.tar.gz \
  -o data/language-source/flores200.tar.gz
uv run --extra language python -m apps.data_ingestion.language.ingest_language \
  --archive data/language-source/flores200.tar.gz --output-dir data/language \
  --revision e73636d4f797dec63c3081bb6ed5c7b0bb3f2089
```

Prepared tensors are loaded without Transformers. The presets
`language_tnbbeta`, `language_vmf`, and `language_power_spherical` share a fixed
Gaussian observation scale of 1. Use a `_d16` suffix for an ambient
16-dimensional latent instead of 3. The vMF sampler uses Wood's rejection
envelope and the common S-VAE pathwise approximation for the concentration
gradient. Its analytic KL uses scaled Bessel functions evaluated on CPU.

```sh
uv run python -m apps.training.train_main \
  --config language_vmf --seed 0 --num-epochs 20 --num-samples 16 \
  --checkpoint-dir checkpoints/language-vmf \
  --metrics-file metrics/language-vmf.jsonl
uv run python -m apps.evaluation.language \
  --checkpoint checkpoints/language-vmf/epoch-000020
```

Language runs log validation each epoch and evaluate the held-out test split at
the end. Run the evaluation command without a checkpoint for the frozen-input
baseline. With a checkpoint it also reports cosine translation retrieval from
posterior draws, mean directions, and the tangent projection of a language axis
fitted on the training representations. Language readout is a nearest-centroid
probe. Retrieval candidates come from the target language in the evaluation split.

To inspect decoded sentences, retrieve text from the prepared training corpus:

```python
import torch

from tnb_vae import data, serialization

model = serialization.load_checkpoint("checkpoints/language-vmf/epoch-000020")
model.eval()
dataset = data.build_dataset(model.config.dataset)
with torch.inference_mode():
    embeddings, *_ = next(iter(dataset.test_dataloader()))
    latent = model.encode(embeddings[:1]).sample()
    query = model.decode(latent).mean

neighbors = dataset.nearest_neighbors(query, k=3)
```

Nearest-neighbor lookup returns existing text by cosine similarity in the
standardized embedding space. Pass `language_id` to restrict the candidate set
using the language ordering in `data/language/manifest.json`.
