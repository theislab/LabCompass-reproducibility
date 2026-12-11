#!/bin/bash

#SBATCH --job-name=R1.2v_finD3
#SBATCH --output=R1.2v_finD3_%j.out
#SBATCH --error=R1.2v_finD3_%j.out
#SBATCH --partition=cpu_p
#SBATCH --qos=cpu_normal
#SBATCH --cpus-per-task=8
#SBATCH --mem=500G
#SBATCH --nice=0
#SBATCH --time=08:00:00

# Referee comment R1.2.v, final version: stage D3 = arm C D4 training file (paper D3 + 259) + loop-3 proposals
# 270-275 (measured in LPHO015). Inputs are only read; writes data_final/D3/.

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
R="$REPO_ROOT/project_folder/revisions/R1.2_v_fixed_config"
PY=/home/icb/alessandro.palma/miniconda3/envs/sc_exp_design_12/bin/python
echo "Job ID: $SLURM_JOB_ID  Node: $SLURMD_NODENAME"
date
"$PY" -u "$REPO_ROOT/scripts/revisions/R1.2v_write_final_d3_data.py" \
    --base "$R/data_armC/D4/adata_train.h5ad" \
    --prospective "$R/data/test_lpho015/adata_prospective.h5ad" \
    --add 270,271,272,273,274,275 \
    --out-dir "$R/data_final/D3"
date
