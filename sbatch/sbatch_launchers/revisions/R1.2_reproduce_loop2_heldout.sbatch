#!/bin/bash

#SBATCH --job-name=R1.2_loop2_repro
#SBATCH --output=R1.2_loop2_repro_%j.out
#SBATCH --error=R1.2_loop2_repro_%j.out
#SBATCH --partition=gpu_p
#SBATCH --qos=gpu_normal
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=500G
#SBATCH --nice=0
#SBATCH --time=12:00:00
#SBATCH --constraint="h100_80gb"

# Referee comment R1.2.iii: reproduce Supp Tables 13 and 14 for all four Loop 2 held-out designs
# with the paper's checkpoints. Reads checkpoints and data; writes only to the output directory.
# Usage: sbatch R1.2_reproduce_loop2_heldout.sbatch [extra args, e.g. --seeds 0]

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
/home/icb/alessandro.palma/miniconda3/envs/sc_exp_design_12/bin/python -u "$REPO_ROOT/scripts/revisions/R1.2_reproduce_loop2_heldout.py" \
    --out-dir "$REPO_ROOT/project_folder/revisions/R1.2_heldout/reproduce_paper" "$@"
date
