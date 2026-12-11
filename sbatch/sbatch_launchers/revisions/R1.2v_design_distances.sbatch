#!/bin/bash

#SBATCH --job-name=R1.2v_dist
#SBATCH --output=R1.2v_dist_%j.out
#SBATCH --error=R1.2v_dist_%j.out
#SBATCH --partition=cpu_p
#SBATCH --qos=cpu_normal
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --nice=0
#SBATCH --time=00:30:00

# Referee comment R1.2.v: design-space distance matrices under several normalizations (hold-out construction).
# Reads small per-design / per-well tables; writes only to the output directory.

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
IN="$PF/revisions/R1.1_donors/panel_candidates/all_wells"
PY=/home/icb/alessandro.palma/miniconda3/envs/sc_exp_design_12/bin/python
echo "Job ID: $SLURM_JOB_ID  Node: $SLURMD_NODENAME  Repo: $REPO_ROOT"
date
"$PY" -u "$REPO_ROOT/scripts/revisions/R1.2v_design_distances.py" \
    --designs "$IN/designs_parameters.csv" \
    --wells-composition "$IN/wells_composition_all.csv" \
    --out-dir "$PF/revisions/R1.2_v_fixed_config/design_distances" \
    "$@"
date
