#!/bin/bash

#SBATCH --job-name=R2_dotplot
#SBATCH --output=R2_dotplot_%j.out
#SBATCH --error=R2_dotplot_%j.out
#SBATCH --partition=cpu_p
#SBATCH --qos=cpu_normal
#SBATCH --cpus-per-task=4
#SBATCH --mem=64G
#SBATCH --nice=0
#SBATCH --time=01:00:00

# Referee comment on Fig. 2F: marker dotplot for all 24 annotated cell types (the paper shows 14).
# Reads loop1_annotated_500k.h5ad (same file as Fig. 2F); writes only to the output directory.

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
echo "Job ID: $SLURM_JOB_ID  Node: $SLURMD_NODENAME"
date
"$PY" -u "$REPO_ROOT/scripts/revisions/R2_full_marker_dotplot.py" \
    --adata "$PF/derived/loop1_annotated_500k.h5ad" \
    --out-dir "$PF/revisions/R2_fig2F_all_celltypes"
date
