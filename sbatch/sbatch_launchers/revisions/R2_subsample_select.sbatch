#!/bin/bash

#SBATCH --job-name=R2_subsel
#SBATCH --output=R2_subsel_%j.out
#SBATCH --error=R2_subsel_%j.out
#SBATCH --partition=cpu_p
#SBATCH --qos=cpu_normal
#SBATCH --cpus-per-task=2
#SBATCH --mem=16G
#SBATCH --nice=0
#SBATCH --time=00:30:00

# Referee comment R2 (final point): draw the stratified, coverage-based subsamples of the 116-design initial
# screen and write one training manifest per (N, draw, replay step).

if [ -n "${SLURM_JOB_ID:-}" ]; then
    SCRIPT_PATH="$(scontrol show job "$SLURM_JOB_ID" | awk -F= '/Command=/{print $2; exit}' | awk '{print $1}')"
else
    SCRIPT_PATH="${BASH_SOURCE[0]}"
fi
SCRIPT_DIR="$(cd "$(dirname "$SCRIPT_PATH")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/../../.." && pwd)"
[ -d "$REPO_ROOT/scripts" ] || { echo "ERROR: REPO_ROOT resolved to '$REPO_ROOT'" >&2; exit 1; }

PF="$REPO_ROOT/project_folder"
PY=/home/icb/alessandro.palma/miniconda3/envs/sc_exp_design_12/bin/python
echo "Job ID: $SLURM_JOB_ID  Node: $SLURMD_NODENAME"
date
"$PY" -u "$REPO_ROOT/scripts/revisions/R2_subsample_select.py" \
    --designs-csv "$PF/revisions/R1.1_donors/panel_candidates/all_wells/designs_parameters.csv" \
    --stage-designs "$PF/revisions/R1.2_v_fixed_config/data/checks/stage_designs.csv" \
    --wells-absolute "$PF/revisions/absolute_counts/no_multiplier/wells_absolute.csv" \
    --sizes 20,40,116 --draws 2 \
    --out-dir "$PF/revisions/R2_subsampling"
date
