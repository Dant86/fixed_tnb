# Descriptor Refactor Implementation Plan

**Goal:** Build models and prepared datasets from typed, reusable configuration.
**Architecture:** Frozen nested descriptors, explicit factories, named config instances.
**Tech Stack:** Python 3.12, PyTorch, pytest, Ruff, Pyright.
**Spec:** docs/superpowers/specs/2026-11-18-descriptors-design.md

## Constraints
Preserve apps except MNIST ingestion. No class registry compatibility layer.
Do not commit the existing wholly untracked repository as part of this work.

## Review Focus
- Model parameters must participate in optimizers and state dictionaries.
- Spherical scalar heads must not introduce spurious batch dimensions.
- Ingestion must preserve global RNG state and reproduce both splits.
- Loaders must reject incompatible saved tensor schemas.
- Duplicate config names must not silently replace existing presets.

## Tasks
- [x] Add model/config tests; observe missing descriptor interfaces; implement
  backbones/shallow_mlp.py, prob_models/{base,bernoulli,spherical_tnbbeta}.py,
  models/factory.py, config.py and instance-based utils/registration.py.
- [x] Add preprocessing/loader tests; observe missing preprocessing API; implement
  data/mnist.py, data/factory.py, and ingestion CLI. Save train.pt/test.pt tensor
  dictionaries with images, labels, seed. Use MNISTDescriptor(root, batch_size).
- [x] Migrate sampling tests to pytest; standardize source imports/docstrings;
  configure dev dependencies and checks. Run pytest, ruff check, ruff format
  --check, and pyright. Review entire result and document usage in README.

## Verification

24 pytest tests passed; CUDA-only test skipped on this host. Ruff lint and
format checks passed for all 25 scoped Python files. Pyright standard mode
reported zero errors and warnings. Independent reviewer found no actionable
correctness issues and independently reproduced the pytest result.

Implementation choices: explicit descriptor dispatch; default preset mnist_vae;
separate train/test seeds 0/1 by default; schema checks performed once at load;
training app intentionally unchanged. No raw MNIST download was performed.
