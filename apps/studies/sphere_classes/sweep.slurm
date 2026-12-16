#!/usr/bin/env bash
#SBATCH --job-name=sphere-classes
#SBATCH --partition=general
#SBATCH --qos=general
#SBATCH --gres=gpu:1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --time=00:30:00
#SBATCH --array=0-143%4
#SBATCH --output=logs/sphere-classes_%A_%a.out
#SBATCH --requeue

set -euo pipefail

output_root=${1:?Usage: sbatch apps/studies/sphere_classes/sweep.slurm OUTPUT_DIR [training flags]}
shift
repo=${SLURM_SUBMIT_DIR:?Submit from the repository root.}
cd "$repo"
python_bin=${PYTHON_BIN:-"$repo/.venv/bin/python"}
export OMP_NUM_THREADS=${SLURM_CPUS_PER_TASK:-1}
export MKL_NUM_THREADS=$OMP_NUM_THREADS

# The array size is the product of these six axis lengths.
dims=(3 8)
kappas=(1 5 20)
overlaps=(0.10 0.30)
tau_ratios=(1 4)
imbalances=(1 10)
seeds=(0 1 2)

task=${SLURM_ARRAY_TASK_ID:?Submit this script as a Slurm array.}
total=$(( ${#dims[@]} * ${#kappas[@]} * ${#overlaps[@]} * ${#tau_ratios[@]} * ${#imbalances[@]} * ${#seeds[@]} ))
if (( task < 0 || task >= total )); then
    echo "Array index $task is outside 0–$((total - 1))." >&2
    exit 2
fi

index=$task
seed=${seeds[index % ${#seeds[@]}]}
index=$((index / ${#seeds[@]}))
imbalance=${imbalances[index % ${#imbalances[@]}]}
index=$((index / ${#imbalances[@]}))
tau_ratio=${tau_ratios[index % ${#tau_ratios[@]}]}
index=$((index / ${#tau_ratios[@]}))
overlap=${overlaps[index % ${#overlaps[@]}]}
index=$((index / ${#overlaps[@]}))
kappa=${kappas[index % ${#kappas[@]}]}
dim=${dims[index / ${#kappas[@]}]}

output="$output_root/${SLURM_ARRAY_JOB_ID}/task-$task.pt"
if [[ -f "$output" ]]; then
    echo "Completed output already exists: $output"
    exit 0
fi

exec "$python_bin" -u -m apps.studies.sphere_classes.main \
    --device cuda --output "$output" --latent-dim "$dim" --kappa "$kappa" \
    --overlap "$overlap" --tau-ratio "$tau_ratio" --imbalance "$imbalance" --seed "$seed" \
    "$@"
