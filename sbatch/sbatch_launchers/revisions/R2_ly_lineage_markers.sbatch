#!/bin/bash

#SBATCH --job-name=R2_ly_markers
#SBATCH --output=R2_ly_markers_%j.out
#SBATCH --error=R2_ly_markers_%j.out
#SBATCH --partition=cpu_p
#SBATCH --qos=cpu_normal
#SBATCH --cpus-per-task=16
#SBATCH --mem=200G
#SBATCH --nice=0
#SBATCH --time=08:00:00

# Referee comment on the LY-cocktail "early B-like" designs (DLL4 / T lineage): single-cell marker evidence.
# Designs: Pre-ProB targets and bases without cocktail (245, 246, 247, 251), the LY-supplemented designs
# (252-255) and the LPHO015 Pre-ProB designs the model dosed with cocktail (274, 275).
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
PY=/home/icb/alessandro.palma/miniconda3/envs/sc_exp_design_12/bin/python
DESIGNS="${1:-245,246,247,251,252,253,254,255,274,275}"
echo "Job ID: $SLURM_JOB_ID  Node: $SLURMD_NODENAME  Designs: $DESIGNS"
date
"$PY" -u "$REPO_ROOT/scripts/revisions/R2_ly_lineage_markers.py" \
    --adata "$PF/output/loops/data/loop5/adata_full.h5ad" \
    --lab-sheet "$PF/data/gdrive/LPHO015/LPHO015/LPHO015_cheatsheet_sample_info 1.xlsx" \
    --classifier "$PF/output/checkpoints/cell_type_classifier/2026-04-08_00-00-38/easy-monkey-341_TargetPredictionModel.pkl" \
    --designs "$DESIGNS" \
    --out-dir "$PF/revisions/R2_ly_markers"
date
