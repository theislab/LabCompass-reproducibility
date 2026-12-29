#!/bin/bash

#SBATCH --job-name=R2_subdata
#SBATCH --output=R2_subdata_%j.out
#SBATCH --error=R2_subdata_%j.out
#SBATCH --partition=cpu_p
#SBATCH --qos=cpu_normal
#SBATCH --cpus-per-task=8
#SBATCH --mem=500G
#SBATCH --nice=0
#SBATCH --time=12:00:00

# Referee comment R2 (final point): write the per-(subsample, step) training files for the loop replay.
# One job per source stage, so each 38-52 GB stage file is read once.
# Usage: sbatch R2_subsample_write_data.sbatch <D1|D2.5|D3> [extra args]

set -euo pipefail
SRC=${1:?source stage D1, D2.5 or D3}
shift || true
if [ -n "${SLURM_JOB_ID:-}" ]; then
    SCRIPT_PATH="$(scontrol show job "$SLURM_JOB_ID" | awk -F= '/Command=/{print $2; exit}' | awk '{print $1}')"
else
    SCRIPT_PATH="${BASH_SOURCE[0]}"
fi
SCRIPT_DIR="$(cd "$(dirname "$SCRIPT_PATH")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/../../.." && pwd)"
[ -d "$REPO_ROOT/scripts" ] || { echo "ERROR: REPO_ROOT resolved to '$REPO_ROOT'" >&2; exit 1; }

PF="$REPO_ROOT/project_folder"
R="$PF/revisions/R1.2_v_fixed_config"
S="$PF/revisions/R2_subsampling"
PY=/home/icb/alessandro.palma/miniconda3/envs/sc_exp_design_12/bin/python

case "$SRC" in
    D1)   STAGE="armC/D1";   PATH_IN="$R/data_armC/D1/adata_train.h5ad" ;;
    D2.5) STAGE="armC/D2.5"; PATH_IN="$R/data_armC/D2.5/adata_train.h5ad" ;;
    D3)   STAGE="final/D3";  PATH_IN="$R/data_final/D3/adata_train.h5ad" ;;
    *) echo "ERROR: unknown source stage '$SRC'" >&2; exit 1 ;;
esac

echo "Job ID: $SLURM_JOB_ID  Node: $SLURMD_NODENAME  source: $STAGE"
date
"$PY" -u "$REPO_ROOT/scripts/revisions/R2_subsample_write_data.py" \
    --manifest-dir "$S/manifests" \
    --source "$STAGE" --source-path "$PATH_IN" \
    --out-dir "$S/data" --skip-existing "$@"
date
