# Spherical class study

Each run trains a diagonal Gaussian VAE and a diagonal STNB VAE on the same
labeled vMF mixture. The labels and teacher latents are held out from training.
Both models start with the same decoder weights and use the same minibatch
order. The Gaussian uses a standard normal prior and STNB uses a uniform
spherical prior.

## Run one setting

From the repository root with the project environment available:

```sh
.venv/bin/python -m apps.studies.sphere_classes.main \
    --output metrics/sphere_classes/example.pt --latent-dim 3 --kappa 5 \
    --imbalance 10 --overlap 0.10 --tau-ratio 4 --seed 0
```

`--kappa` sets the observation map's condition number. `--imbalance` and
`--tau-ratio` set the max-to-min ratios of class probability and vMF
concentration. `--overlap` sets the mean fraction of each class outside its
45-degree cap, weighting classes equally. The default signed layout uses six
class means along three axes at every swept dimension. Use
`--class-layout orthogonal --n-classes 6 --latent-dim 6` for six orthogonal
means. The observation width defaults to the latent dimension.

Hold `--data-seed` fixed across training replicates and vary `--seed`. See
`--help` for training budget, sampling, and remaining data options.

## Run the DSI sweep

The job array requests one GPU per task and runs up to four tasks at once on
the `general` partition and QoS. The default grid covers two dimensions,
three map condition numbers, two overlap levels, two concentration ratios,
two imbalance levels, and three training seeds. Adjust the array bounds
alongside the grid axes when changing their lengths.

```sh
mkdir -p logs
sbatch apps/studies/sphere_classes/sweep.slurm /path/to/writable/sweep-results
```

The script uses the checkout's `.venv/bin/python` by default. Set
`PYTHON_BIN` to the absolute path of another prepared environment's Python
when needed. Optional training flags follow the output directory. Outputs go
to `OUTPUT_DIR/ARRAY_JOB_ID/task-TASK_ID.pt`.

Each task has a 30-minute time limit. A preempted task can restart from its
initial seeds. A task that already published its result exits successfully on
requeue. [DSI batch jobs](https://cluster-policy.ds.uchicago.edu/using-the-cluster/batch-jobs/)

## Read the results

```python
import torch

result = torch.load("metrics/sphere_classes/example.pt", weights_only=True)
classes = result["held_out"]["classes"]           # [observations]
true_latents = result["held_out"]["latents"]      # [observations, latent_dim]
observations = result["held_out"]["observed"]     # [observations, observed_dim]
gaussian = result["posterior_samples"]["gaussian"]  # [observations, draws, latent_dim]
stnb = result["posterior_samples"]["stnb"]        # [observations, draws, latent_dim]
history = result["held_out_metrics"]["stnb"]     # epoch, nll, kl, elbo
probes = result["probe_metrics"]["stnb"]         # linear_r2, kernel_r2, n_train, n_test
```

The file includes the resolved CLI settings and the mixture weights,
concentrations, and mean directions. The first axis lines up across every
held-out tensor. Both fitted models learn their own coordinate systems.
For a geometry comparison, use class-colored plots within each model or
compare pairwise angular distances to the teacher. When measuring angular
distances for Gaussian draws, normalize them and keep the original radii
available for a separate plot.


Held-out NLL and KL are example-weighted means in nats per observation.
The history records every 10th epoch and the final epoch for each model.
ELBO is the negative sum of NLL and KL. Use `--eval-draws` to set the
evaluation budget (64 by default).

The linear and RBF kernel ridge probes predict the true teacher latent
coordinates from posterior sample means. Both fit on the same seeded
subset of training examples and report a single multi-output R² on
the held-out split. The score divides the total squared residual by
the total held-out variation across coordinates and subtracts from one.
Constant held-out targets have an undefined score, which is saved as
`None`. The RBF bandwidth uses the median nonzero pairwise distance
between training features. Use `--probe-train-size` to set the training
subset cap (2,048 by default) and `--probe-ridge` to set the ridge penalty
(0.01 by default).
