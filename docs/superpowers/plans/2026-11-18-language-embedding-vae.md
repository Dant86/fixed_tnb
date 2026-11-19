# Language embeddings and spherical posterior baselines

## Goal

Prepare frozen multilingual sentence embeddings for this VAE and compare
Spherical TNBBeta, von Mises–Fisher (vMF), and power-spherical posteriors on
the same input and objective. The first experiment asks whether language
and content occupy distinguishable spherical coordinates when mean
directions are learned per input.

## Proposed defaults

- Pilot data: aligned FLORES-200 English, Spanish, and Arabic sentences.
  Partition the public dev split by source document for training and
  validation, and keep devtest for held-out evaluation. Preserve aligned
  sentence IDs and verify that a source document appearing in devtest does
  not contribute training or validation rows. Use a larger parallel corpus
  if the pilot outgrows the public FLORES data.
- Encoder: frozen XLM-R base with masked mean pooling over non-special
  tokens. Record the exact encoder revision, pooling, truncation, and split
  rule. Check language prediction and translation retrieval on the input
  embeddings before interpreting what the VAE learns.
- Use the same backbone widths, ambient dimension, preprocessing,
  likelihood, training budget, and initialization protocol across families.
  Begin at ambient dimension 3 for visualization, then repeat at 16 to
  give the tangent representation more capacity.
- Reconstruct vectors with an isotropic Gaussian likelihood. Fit feature
  scaling on training data only and keep the observation scale fixed
  across families in the first comparison. Select that scale using
  validation data and report it, since it changes the relative weight of
  reconstruction and KL.
- Use the uniform spherical prior. Keep language and aligned content IDs
  out of the first training objective. Leave mu free for every family.

## 1. Prepare and load the embeddings

- Add `apps/data_ingestion/language/ingest_language.py` to align/filter the
  source rows, fit preprocessing on the training split, and batch encoder
  inference. Put tokenizer/model dependencies in an ingestion-only extra.
- Write `train.pt`, `validation.pt`, `test.pt`, and a JSON manifest under
  `data/language/`. Each tensor file contains float32 `embeddings[N,D]`,
  int64 `language_ids[N]`, and int64 `content_ids[N]`. Reuse content IDs
  for translations and record the language-code map in the manifest.
- Add `src/tnb_vae/data/embeddings.py` with a frozen
  `EmbeddingDatasetDescriptor` and a loader that validates shapes and
  batches prepared tensors. Wire it into the dataset factory and config
  codec. Add a validation loader for this dataset and keep final test
  evaluation separate. Support the existing two-field MNIST batches and
  the three-field embedding batches in training.
- Verify alignment, disjoint source groups, deterministic split assignment,
  preprocessing fit on training only, metadata preservation, and a synthetic
  file round trip. Use an encoder stub for offline unit tests and verify an
  actual prepared sample in a separate smoke run.

## 2. Add the posterior families and continuous likelihood

- Add `distributions/von_mises_fisher.py` and
  `distributions/power_spherical.py`. Use the sibling implementations and
  tests as references. Preserve reparameterized sampling, batched log
  probabilities, and per-example KL to uniform. Check vMF's low/high
  concentration behavior, the higher-dimensional sampler, and the cost of
  special-function evaluation on the intended device.
- Add `models/prob_models/von_mises_fisher.py` and
  `models/prob_models/power_spherical.py`. Pair each frozen descriptor with
  an nn.Module that predicts a unit direction and a positive concentration.
  Test small and large concentrations, sample/batch/event shapes, gradients,
  and the uniform limit at ambient dimensions 3 and 16.
- Add `models/prob_models/gaussian.py` with its descriptor and fixed-scale
  mean head. Keep log_prob elementwise so training sums features exactly once.
- Register descriptor tags in the typed factories and checkpoint codec.
  Keep existing preset names and checkpoint files readable. Add one named
  language preset per posterior family, paired with the same likelihood.
- Generalize the trainer's concrete TNBBeta check to a typed interface for
  a reparameterizable posterior with `kl_to_uniform()`. Preserve the common
  ELBO reduction, metric names, and optional training warmup. Test a short
  training and checkpoint round trip for every new preset plus existing
  MNIST regressions.

## 3. Evaluate the geometry

- On held-out content IDs, report reconstruction, KL, and full ELBO.
  Compare language accuracy from latitude and cross-language retrieval
  from tangent direction against their full embedding baselines.
- Fit any candidate common axis on training representations only. Test
  both an emergent global language axis and local content directions:
  retrieval from the learned mu, and language prediction from p or
  posterior latitude within matched content.
- Include input-embedding probes and paired evaluation splits. Report
  retrieval with language-restricted candidate sets and a chance baseline.
  Use multiple matched seeds, and treat the three-language pilot as a
  feasibility test rather than a general claim about multilingual text.

## Readiness checks

Run pytest, Ruff lint/format, and Pyright. Finish with one real ingestion,
one runnable preset from each family, and an evaluation that verifies
translation pairing on held-out content.
