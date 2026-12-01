#!/bin/bash

#SBATCH --job-name=R1.1_mgk_markers
#SBATCH --output=R1.1_mgk_markers_%j.out
#SBATCH --error=R1.1_mgk_markers_%j.out
#SBATCH --partition=cpu_p
#SBATCH --qos=cpu_normal
#SBATCH --cpus-per-task=8
#SBATCH --mem=150G
#SBATCH --nice=0
#SBATCH --time=04:00:00

# Referee comment R1.1: label-light check of 210 vs 279 (markers, classifier probabilities, run shift).
# Reads the cumulative dataset and the classifier; writes only to the output directory.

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
PF="$REPO_ROOT/project_folder"
echo "Job ID: $SLURM_JOB_ID  Node: $SLURMD_NODENAME"; date
/home/icb/alessandro.palma/miniconda3/envs/sc_exp_design_12/bin/python -u "$REPO_ROOT/scripts/revisions/R1.1_mgk_marker_check.py" \
    --adata "$PF/output/loops/data/loop5/adata_full.h5ad" \
    --classifier "$PF/output/checkpoints/cell_type_classifier/2026-04-08_00-00-38/easy-monkey-341_TargetPredictionModel.pkl" \
    --out-dir "$PF/revisions/R1.1_donors/mgk_marker_check" "$@"
date
