#!/bin/bash

#SBATCH --job-name=R1.2v_holdout_seeds
#SBATCH --output=R1.2v_holdout_seeds_%j.out
#SBATCH --error=R1.2v_holdout_seeds_%j.out
#SBATCH --partition=cpu_p
#SBATCH --qos=cpu_normal
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --nice=0
#SBATCH --time=02:00:00

# Referee comment R1.2.v: screen-only hold-out draw repeated over seeds, to check stability.
# Usage: sbatch R1.2v_holdout_seeds.sbatch <out-subdir> <seeds, comma-separated> [extra args for the draw script]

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

OUT_SUB="$1"; SEEDS="$2"; shift 2
PF="$REPO_ROOT/project_folder"
IN="$PF/revisions/R1.1_donors/panel_candidates/all_wells"
OUT="$PF/revisions/R1.2_v_fixed_config/$OUT_SUB"
PY=/home/icb/alessandro.palma/miniconda3/envs/sc_exp_design_12/bin/python
echo "Job ID: $SLURM_JOB_ID  Node: $SLURMD_NODENAME  Out: $OUT  Seeds: $SEEDS"
date
for s in ${SEEDS//,/ }; do
    "$PY" -u "$REPO_ROOT/scripts/revisions/R1.2v_holdout_draw.py" \
        --designs "$IN/designs_parameters.csv" --out-dir "$OUT/seed_$s" --seed "$s" "$@" 2>&1 | grep -v -i warn
done
date
