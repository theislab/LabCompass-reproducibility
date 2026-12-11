#!/bin/bash

#SBATCH --job-name=R2_loop_accounting
#SBATCH --output=R2_loop_accounting_%j.out
#SBATCH --error=R2_loop_accounting_%j.out
#SBATCH --partition=cpu_p
#SBATCH --qos=cpu_normal
#SBATCH --cpus-per-task=2
#SBATCH --mem=32G
#SBATCH --nice=0
#SBATCH --time=02:00:00

# Referee comment (reporting): complete accounting of the conditions evaluated in each loop, with outcomes
# and the training data each loop model had. Reads the design list of each loop's training file; writes only
# to the output directory.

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
"$PY" -u "$REPO_ROOT/scripts/revisions/R2_loop_accounting.py" \
    --crosswalk "$PF/revisions/R1.1_donors/R1.1_design_crosswalk_DRAFT.xlsx" \
    --wells-absolute "$PF/revisions/absolute_counts/with_multiplier/wells_absolute.csv" \
    --loops-dir "$PF/output/loops/data" \
    --out-dir "$PF/revisions/loop_accounting"
