#!/bin/bash

#SBATCH --job-name=R1.1_label_wells
#SBATCH --output=R1.1_label_wells_%j.out
#SBATCH --error=R1.1_label_wells_%j.out
#SBATCH --partition=cpu_p
#SBATCH --qos=cpu_normal
#SBATCH --cpus-per-task=16
#SBATCH --mem=200G
#SBATCH --nice=0
#SBATCH --time=12:00:00

# Referee comment R1.1.iii: label all wells with one classifier, to rank panel candidates.
# Reads the cumulative dataset and the classifier; writes only to the output directory.
# Usage: sbatch R1.1_label_all_wells.sbatch [out-subdir] [extra args for the script]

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

OUT_SUB="${1:-all_wells}"
shift || true
PF="$REPO_ROOT/project_folder"
PY=/home/icb/alessandro.palma/miniconda3/envs/sc_exp_design_12/bin/python

echo "Job ID: $SLURM_JOB_ID  Node: $SLURMD_NODENAME  Repo: $REPO_ROOT  Out: $OUT_SUB"
date
"$PY" -u "$REPO_ROOT/scripts/revisions/R1.1_label_all_wells.py" \
    --adata "$PF/output/loops/data/loop5/adata_full.h5ad" \
    --lab-sheet "$PF/data/gdrive/LPHO015/LPHO015/LPHO015_cheatsheet_sample_info 1.xlsx" \
    --classifier "$PF/output/checkpoints/cell_type_classifier/2026-04-08_00-00-38/easy-monkey-341_TargetPredictionModel.pkl" \
    --out-dir "$PF/revisions/R1.1_donors/panel_candidates/$OUT_SUB" \
    "$@"
date
