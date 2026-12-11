#!/bin/bash

#SBATCH --job-name=R1.2v_dataC
#SBATCH --output=R1.2v_dataC_%j.out
#SBATCH --error=R1.2v_dataC_%j.out
#SBATCH --partition=cpu_p
#SBATCH --qos=cpu_normal
#SBATCH --cpus-per-task=8
#SBATCH --mem=500G
#SBATCH --nice=0
#SBATCH --time=12:00:00

# Referee comment R1.2.v, arm C: per-stage training files WITH the nine screen hold-out designs (no test file).
# Reads the paper's stage files (never modified); writes only to the output directory.
# Usage: sbatch R1.2v_write_holdout_data.sbatch [extra args, e.g. --check-only]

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
D="$PF/output/loops/data"
R="$PF/revisions/R1.2_v_fixed_config"
PY=/home/icb/alessandro.palma/miniconda3/envs/sc_exp_design_12/bin/python
echo "Job ID: $SLURM_JOB_ID  Node: $SLURMD_NODENAME  Repo: $REPO_ROOT"
date
"$PY" -u "$REPO_ROOT/scripts/revisions/R1.2v_write_holdout_data.py" \
    --stage "D1=$D/loop1/adata_full.h5ad" \
    --stage "D2=$D/loop2/replicate/adata_full.h5ad" \
    --stage "D2.5=$D/loop2p5/replicate/adata_full.h5ad" \
    --stage "D3=$D/loop3/replicate/adata_full.h5ad" \
    --stage "D4=$D/loop4/replicate/adata_full.h5ad" \
    --holdout-json "$R/holdout_final/seed_0/run_info.json" \
    --keep-holdout \
    --out-dir "$R/data_armC" \
    "$@"
date
