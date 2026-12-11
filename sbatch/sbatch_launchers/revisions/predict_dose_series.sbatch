#!/bin/bash

#SBATCH --job-name=dose_series
#SBATCH --output=dose_series_%j.out
#SBATCH --error=dose_series_%j.out
#SBATCH --partition=gpu_p
#SBATCH --qos=gpu_normal
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=500G
#SBATCH --nice=0
#SBATCH --time=12:00:00
#SBATCH --constraint="h100_80gb"

# Forward-model prediction for a dose series on a base recipe (default: UM171 on the 210 recipe, Loop 4 model).
# Usage: sbatch predict_dose_series.sbatch [extra args]

if [ -n "${SLURM_JOB_ID:-}" ]; then
    SCRIPT_PATH="$(scontrol show job "$SLURM_JOB_ID" | awk -F= '/Command=/{print $2; exit}' | awk '{print $1}')"
else
    SCRIPT_PATH="${BASH_SOURCE[0]}"
fi
SCRIPT_DIR="$(cd "$(dirname "$SCRIPT_PATH")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/../../.." && pwd)"
if [ ! -d "$REPO_ROOT/scripts" ]; then
    echo "ERROR: REPO_ROOT resolved to '$REPO_ROOT', which is not the repository." >&2
    exit 1
fi
echo "Job ID: $SLURM_JOB_ID  Node: $SLURMD_NODENAME"; nvidia-smi --query-gpu=name,memory.total --format=csv; date
/home/icb/alessandro.palma/miniconda3/envs/sc_exp_design_12/bin/python -u "$REPO_ROOT/scripts/revisions/predict_dose_series.py" \
    --out-dir "$REPO_ROOT/project_folder/revisions/misc/um171_35_vs_70" "$@"
date
