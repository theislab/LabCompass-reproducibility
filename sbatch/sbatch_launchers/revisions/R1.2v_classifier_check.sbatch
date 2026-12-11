#!/bin/bash

#SBATCH --job-name=R1.2v_clf_check
#SBATCH --output=R1.2v_clf_check_%j.out
#SBATCH --error=R1.2v_clf_check_%j.out
#SBATCH --partition=cpu_p
#SBATCH --qos=cpu_normal
#SBATCH --cpus-per-task=4
#SBATCH --mem=64G
#SBATCH --nice=0
#SBATCH --time=02:00:00

# Referee comment R1.2.v: read-only check of the evaluation classifier (easy-monkey-341):
# its training data, whether it saw the hold-out designs, and its configuration.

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
"$PY" -u "$REPO_ROOT/scripts/revisions/R1.2v_classifier_check.py" \
    --classifier "$PF/output/checkpoints/cell_type_classifier/2026-04-08_00-00-38/easy-monkey-341_TargetPredictionModel.pkl" \
    --holdout-json "$R/holdout_final/seed_0/run_info.json" \
    --candidate "$PF/derived/loop0_annotated_500k.h5ad" \
    --candidate "$PF/derived/loop1_annotated_500k.h5ad" \
    --candidate "$PF/derived/loop2_reannotated.h5ad" \
    --wandb-dir "$PF/output/logs/forward/cell_type_classifier/2026-04-08_00-00-38/wandb" \
    --out-dir "$R/classifier_check"
date
