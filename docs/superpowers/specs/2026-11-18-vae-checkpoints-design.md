# VAE composition and checkpoints

Approved structure: vae.py holds VAEConfig and VAE; presets.py holds named config
instances; serialization/checkpoint.py defines free save_checkpoint and
load_checkpoint functions, re-exported by serialization/__init__.py via __all__; serialization/config_codec.py handles descriptor JSON.
VAE owns registered posterior/likelihood modules and stores the immutable config,
without loading datasets. encode/decode return distributions. forward performs
reparameterized encoding and decoding; objectives and optimizers remain outside.

Model-only checkpoints contain versioned config.json and weights.pt. The full
config, not a registry key, reconstructs the architecture. Tagged descriptor JSON
uses explicit known-type decoding and validation. Paths remain literal strings.
Weights are loaded with weights_only=True, strictly, on CPU before device movement.
Preserve tensor dtypes from the state dictionary. New models use training mode;
call eval explicitly for inference. Optimizer, RNG, and progress are not stored.
Save stages in a sibling temporary directory, refuses existing destinations, and
publishes after both writes succeed. Concurrent saves to one destination are not
supported. No model classes are pickled.

Alternatives considered: methods on VAE (rejected by user); implementation in
serialization/__init__.py (corrected by user to checkpoint.py with public
re-exports); separate config.py (rejected in favor of co-location with the model).
