#!/bin/bash

#SBATCH --job-name=R2_fig4efull
#SBATCH --output=R2_fig4efull_%j.out
#SBATCH --error=R2_fig4efull_%j.out
#SBATCH --partition=cpu_p
#SBATCH --qos=cpu_normal
#SBATCH --cpus-per-task=4
#SBATCH --mem=160G
#SBATCH --nice=0
#SBATCH --time=04:00:00

# Referee comment on Fig. 4E: the published panels come from three objects each capped at 500k cells, so
# designs enter with 4,098, 55,555 or 125,000 cells. This redraws the marker panels from the complete flow
# data (loop1 52.1M cells, loop2 56.2M), summarised per design so the result does not depend on depth.
# Source: loop2p5/replicate/adata_full.h5ad, the cumulative object (60.7M cells, 135 designs) that holds
# every design including the generated ones. NOT loop2/adata_full.h5ad, which is the training pool at Loop 2
# and contains neither 239/240/248 nor the Loop 2.5 designs.
# Reads only the two marker columns and experiment_number; writes only to the output directory.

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
"$PY" -u "$REPO_ROOT/scripts/revisions/R2_fig4e_fulldata.py" \
    --full "$PF/output/loops/data/loop2p5/replicate/adata_full.h5ad" \
    --accounting "$PF/revisions/loop_accounting/loop_accounting.xlsx" \
    --equal-cells 20000 \
    --out-dir "$PF/revisions/R2_fig4e_full"
date
