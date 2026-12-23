#!/bin/bash

#SBATCH --job-name=R2_fig4e
#SBATCH --output=R2_fig4e_%j.out
#SBATCH --error=R2_fig4e_%j.out
#SBATCH --partition=cpu_p
#SBATCH --qos=cpu_normal
#SBATCH --cpus-per-task=4
#SBATCH --mem=96G
#SBATCH --nice=0
#SBATCH --time=02:00:00

# Referee comment on Fig. 4E: name the unhighlighted high-marker designs, show why the per-cell spread is
# wide, and redraw both panels with the positive reference designs in their own colour.
# Reads the three objects the Fig. 4E notebook concatenates; writes only to the output directory.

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
"$PY" -u "$REPO_ROOT/scripts/revisions/R2_fig4e_designs.py" \
    --loop1 "$PF/output/loops/data/loop1/adata_500k.h5ad" \
    --loop2 "$PF/derived/annotated/loop2_annotated.h5ad" \
    --loop2p5 "$PF/derived/annotated/loop2p5_annotated.h5ad" \
    --accounting "$PF/revisions/loop_accounting/loop_accounting.xlsx" \
    --equal-cells 4098 \
    --out-dir "$PF/revisions/R2_fig4e_equal"
date
