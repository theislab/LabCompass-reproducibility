#!/bin/bash

#SBATCH --job-name=abs_counts
#SBATCH --output=abs_counts_%j.out
#SBATCH --error=abs_counts_%j.out
#SBATCH --partition=cpu_p
#SBATCH --qos=cpu_normal
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --nice=0
#SBATCH --time=00:30:00

# Referee point on marker-derived labels: absolute cell numbers from bead counts (provisional formula),
# with and without the 2^n multiplier. Reads small per-well tables; writes only to the output directory.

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
R1="$PF/revisions/R1.1_donors"
PY=/home/icb/alessandro.palma/miniconda3/envs/sc_exp_design_12/bin/python
echo "Job ID: $SLURM_JOB_ID  Node: $SLURMD_NODENAME"
for flag in "" "--no-multiplier"; do
    echo "===== absolute counts ${flag:-with multiplier}"
    "$PY" -u "$REPO_ROOT/scripts/revisions/absolute_counts.py" \
        --wells "$R1/panel_candidates/all_wells/wells_composition_all.csv" \
        --crosswalk "$R1/R1.1_design_crosswalk_DRAFT.xlsx" \
        --out-dir "$PF/revisions/absolute_counts" $flag || exit 1
    sub=$([ -z "$flag" ] && echo with_multiplier || echo no_multiplier)
    "$PY" -u "$REPO_ROOT/scripts/revisions/absolute_counts_trends.py" \
        --wells-absolute "$PF/revisions/absolute_counts/$sub/wells_absolute.csv" \
        --out-dir "$PF/revisions/absolute_counts/$sub/trends" \
        --tag "[$sub, provisional formula]" || exit 1
done
date
