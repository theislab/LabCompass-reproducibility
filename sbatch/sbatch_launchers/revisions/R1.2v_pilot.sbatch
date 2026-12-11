#!/bin/bash

#SBATCH --job-name=R1.2v_pilot
#SBATCH --output=R1.2v_pilot_%j.out
#SBATCH --error=R1.2v_pilot_%j.out
#SBATCH --partition=gpu_p
#SBATCH --qos=gpu_normal
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=6
#SBATCH --mem=500G
#SBATCH --nice=0
#SBATCH --time=06:00:00

# Referee comment R1.2.v, pilot: one short forward-model training on the D1 hold-out data with the
# settings of the paper's searches (15-parameter input), slim checkpoint and run summary; then a check that
# the slim checkpoint loads through the evaluation path and generates cells for the hold-out designs.
# Usage: sbatch R1.2v_pilot.sbatch [num_training_steps (default 3000)] [valid_freq (default 1000)]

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

STEPS="${1:-3000}"
VALID="${2:-1000}"
export R12V_RUN_TAG="pilot"
export HYDRA_FULL_ERROR=1
R="$REPO_ROOT/project_folder/revisions/R1.2_v_fixed_config"
PY=/home/icb/alessandro.palma/miniconda3/envs/sc_exp_design_12/bin/python
cd "$REPO_ROOT" || exit 1
echo "Job ID: $SLURM_JOB_ID  Node: $SLURMD_NODENAME  Repo: $REPO_ROOT  steps: $STEPS  valid every: $VALID"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
date

# same settings as sbatch/sbatch_launchers/forward/sweep/sweep_cfm_loops.sbatch (Loop 3 branch: 15 parameters),
# single run instead of a search, short training
# CHECK_ONLY=1 skips training and re-runs the check on the newest pilot checkpoint
if [ "${CHECK_ONLY:-0}" != "1" ]; then
"$PY" -u scripts/forward/train/train_flow_matching.py \
    annotation=bloodplus_loop3 \
    transforms=bloodplus \
    paths=r12v_D1 \
    vf=default_protocol_concat_loop3 \
    data=protocol_concat \
    data.sample_rep="X_channel_standardized+X_scatter_standardized" \
    callbacks.wandb_project_name="R1.2v_pilot" \
    callbacks.slim_checkpoint=true \
    split.mode=in-distribution \
    split.obs_column='"protocol_id"' \
    split.unique_value_ids=0 \
    training.num_training_steps="$STEPS" \
    training.valid_freq="$VALID"
status=$?
date
if [ $status -ne 0 ]; then
    echo "training failed (exit $status)"; exit $status
fi
fi

"$PY" -u scripts/revisions/R1.2v_pilot_check.py \
    --run-root "$R/checkpoints/pilot" \
    --test-h5ad "$R/data/test/adata_holdout.h5ad" \
    --out-dir "$R/pilot_check"
date
