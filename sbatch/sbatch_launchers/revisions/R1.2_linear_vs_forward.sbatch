#!/bin/bash

#SBATCH --job-name=R1.2_linfwd
#SBATCH --output=project_folder/revisions/R1.2_heldout/logs/R1.2_linfwd_%j.out
#SBATCH --error=project_folder/revisions/R1.2_heldout/logs/R1.2_linfwd_%j.out
#SBATCH --partition=gpu_p
#SBATCH --qos=gpu_normal
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=500G
#SBATCH --nice=0
#SBATCH --time=06:00:00

# Linear recipe->composition baseline vs the forward-model pipeline, on the four Loop 2.5 held-out designs.
# Paper Loop 2 checkpoints. Submit from the repository root (log path is relative).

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
cd "$REPO_ROOT"
PY=/home/icb/alessandro.palma/miniconda3/envs/sc_exp_design_12/bin/python
echo "Job ID: $SLURM_JOB_ID  Node: $SLURMD_NODENAME"
date
"$PY" -u scripts/revisions/R1.2_linear_vs_forward.py "$@"
date
