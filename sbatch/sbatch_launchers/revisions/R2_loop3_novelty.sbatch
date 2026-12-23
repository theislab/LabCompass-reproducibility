#!/bin/bash

#SBATCH --job-name=R2_loop3
#SBATCH --output=R2_loop3_%j.out
#SBATCH --error=R2_loop3_%j.out
#SBATCH --partition=cpu_p
#SBATCH --qos=cpu_normal
#SBATCH --cpus-per-task=2
#SBATCH --mem=32G
#SBATCH --nice=0
#SBATCH --time=01:00:00

# Referee comment on Supplementary Fig. 9F: compare the Loop 3 generated designs with the best-performing
# designs already in the augmented training set, not only with each other.
# Reads the design parameter table, the stage membership table and the well-level composition table.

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
"$PY" -u "$REPO_ROOT/scripts/revisions/R2_loop3_novelty.py" \
    --designs-csv "$PF/revisions/R1.1_donors/panel_candidates/all_wells/designs_parameters.csv" \
    --stage-designs "$PF/revisions/R1.2_v_fixed_config/data/checks/stage_designs.csv" \
    --wells-absolute "$PF/revisions/absolute_counts/no_multiplier/wells_absolute.csv" \
    --out-dir "$PF/revisions/R2_loop3_novelty"
date
