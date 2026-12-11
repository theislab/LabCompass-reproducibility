#!/bin/bash

#SBATCH --job-name=prosp_yield
#SBATCH --output=prosp_yield_%j.out
#SBATCH --error=prosp_yield_%j.out
#SBATCH --partition=cpu_p
#SBATCH --qos=cpu_normal
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --nice=0
#SBATCH --time=00:30:00

# Referee request: yield per input cell of the generated designs (Excel table, provisional formula).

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
"$PY" -u "$REPO_ROOT/scripts/revisions/prospective_yield_table.py" \
    --wells-absolute "$PF/revisions/absolute_counts/with_multiplier/wells_absolute.csv" \
    --out-dir "$PF/revisions/prospective_yield" || exit 1
date
