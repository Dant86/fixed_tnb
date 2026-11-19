# VAE Checkpoint Implementation Plan

**Goal:** Instantiate and round-trip a VAE using typed configuration and weights.
**Architecture:** Co-located model/config; separate presets and serialization.
**Tech Stack:** Python 3.12, PyTorch, pytest, Ruff, Pyright.
**Spec:** docs/superpowers/specs/2026-11-18-vae-checkpoints-design.md

## Constraints
Google-style documentation/imports; preserve training behavior; only migrate its
config-registry import. No data loading or registry lookup during model restore.

## Review Focus
Malformed descriptors; interrupted writes; existing destinations; saved tensor
dtypes; mismatched state dictionaries.

## Tasks
- [x] Write tests for VAE registration/shape, descriptor round trips, checkpoint
  equivalence, CPU/dtype restoration, malformed files and overwrite refusal.
  Run pytest and observe missing interfaces.
- [x] Implement vae.py and presets.py; migrate package/test imports and the one
  training-script import. Implement config_codec.py and serialization/checkpoint.py; re-export the
  public functions in serialization/__init__.py via __all__.
- [x] Run pytest, Ruff lint/format, and Pyright. Add README usage and get an
  independent review. Resolve findings and rerun all checks.

## Results

39 tests passed; two CUDA-only tests skipped on this host. Ruff lint and format
checks passed (29 scoped files); Pyright reported zero errors or warnings.
Independent review found no actionable issues.

Implementation details: tensor dtype is preserved from weights via strict
assign=True loading, rather than a redundant model-wide dtype JSON field.
VAE validates latent dimension compatibility; forward uses reparameterized
sampling. Dataset paths remain literal. Training app changed only its registry
import. No training-resume state is saved. No commits were made because the
workspace consists of pre-existing untracked user files.
