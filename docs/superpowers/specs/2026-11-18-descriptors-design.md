# Descriptor-based VAE configuration

Agreed design: immutable dataclasses describe backbones, probabilistic models,
and datasets. Each concrete implementation lives beside its descriptor.
Probabilistic descriptors nest backbone descriptors; VAEConfig contains posterior,
likelihood, and dataset descriptors. Explicit typed factories construct fresh
objects. The registry stores named, instantiated VAEConfig presets only.

Remove old class registries and constructors. Keep apps unchanged except the
explicitly authorized MNIST ingestion script. Replace dataset transforms with
loading preprocessed tensors. Ingestion normalizes uint8 pixels, samples one
Bernoulli realization with a dedicated seeded generator (default 0), flattens to
[N, 784] float32, and saves labels and seed alongside each split. No sampling or
image transforms occur in the loader.

Approaches: retain class registries (rejected by user); descriptor dispatch with
named config presets (selected); dynamic descriptor/plugin registration (unneeded
for the existing finite model set). Use explicit factories and union annotations.

Preserve distribution mathematics; correct model parameter registration, spherical
head shapes, and normalized directions. Use Google-style documentation/imports,
pytest, Ruff and Pyright. Tests run without downloading MNIST. Root /data/ stays
ignored, source data package is tracked.
