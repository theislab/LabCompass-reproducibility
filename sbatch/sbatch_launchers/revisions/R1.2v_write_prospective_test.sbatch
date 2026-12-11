#!/bin/bash

#SBATCH --job-name=R1.2v_prosp
#SBATCH --output=R1.2v_prosp_%j.out
#SBATCH --error=R1.2v_prosp_%j.out
#SBATCH --partition=cpu_p
#SBATCH --qos=cpu_normal
#SBATCH --cpus-per-task=8
#SBATCH --mem=400G
#SBATCH --nice=0
#SBATCH --time=08:00:00

# R1.2.v post-hoc addition: build the LPHO015 (261-280) prospective test file and its bands table.
# Reads the loop5 AnnData read-only; writes only to the output directory.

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
R="$PF/revisions/R1.2_v_fixed_config"
PY=/home/icb/alessandro.palma/miniconda3/envs/sc_exp_design_12/bin/python
echo "Job ID: $SLURM_JOB_ID  Node: $SLURMD_NODENAME  Repo: $REPO_ROOT"
date
"$PY" -u "$REPO_ROOT/scripts/revisions/R1.2v_write_prospective_test.py" \
    --source "$PF/output/loops/data/loop5/adata_full.h5ad" \
    --designs "$PF/revisions/R1.1_donors/panel_candidates/all_wells/designs_parameters.csv" \
    --lab-sheet "$PF/data/gdrive/LPHO015/LPHO015/LPHO015_cheatsheet_sample_info 1.xlsx" \
    --proximity "$R/design_distances/stage_proximity_holdout_candidates.csv" \
    --stage-designs "$R/data/checks/stage_designs.csv" \
    --out-dir "$R/data/test_lpho015" \
    "$@"
date
