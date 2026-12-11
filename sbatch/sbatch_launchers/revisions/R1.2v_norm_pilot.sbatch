#!/bin/bash

#SBATCH --job-name=R1.2v_normpilot
#SBATCH --output=R1.2v_normpilot_%j.out
#SBATCH --error=R1.2v_normpilot_%j.out
#SBATCH --partition=gpu_p
#SBATCH --qos=gpu_normal
#SBATCH --gres=gpu:1
#SBATCH --constraint=h100_80gb|b300
#SBATCH --cpus-per-task=6
#SBATCH --mem=320G
#SBATCH --nice=0
#SBATCH --time=08:00:00

# Referee comment R1.2.v, final version: normalisation pilot.
# Usage: sbatch R1.2v_norm_pilot.sbatch <variant>
#   bn   current setup: batch normalisation in the ResNet blocks, one design per mini-batch (sample_groups)
#   ln   layer normalisation (per cell, independent of the batch composition)
#   mix  batch normalisation, mini-batches mixing designs (sample_groups=false)
# Frozen configuration (arm A D1 selection) and settings as arm C, on the arm C D3 training file, but
# 500k steps with validation every 50k, to compare the stability and level of the validation curves.

set -euo pipefail
VAR=${1:?variant bn, ln or mix}
case $VAR in
  bn)  EXTRA=() ;;
  ln)  EXTRA=(vf.resnet_normalization=layer) ;;
  mix) EXTRA=(training.sample_groups=false) ;;
  *) echo "unknown variant $VAR"; exit 1 ;;
esac

if [ -n "${SLURM_JOB_ID:-}" ]; then
    SCRIPT_PATH="$(scontrol show job "$SLURM_JOB_ID" | awk -F= '/Command=/{print $2; exit}' | awk '{print $1}')"
else
    SCRIPT_PATH="${BASH_SOURCE[0]}"
fi
SCRIPT_DIR="$(cd "$(dirname "$SCRIPT_PATH")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/../../.." && pwd)"
[ -d "$REPO_ROOT/scripts" ] || { echo "ERROR: REPO_ROOT resolved to '$REPO_ROOT'" >&2; exit 1; }
export REPO_ROOT HYDRA_FULL_ERROR=1
export R12V_RUN_TAG="normpilot_${VAR}"
R="$REPO_ROOT/project_folder/revisions/R1.2_v_fixed_config"
PY=/home/icb/alessandro.palma/miniconda3/envs/sc_exp_design_12/bin/python
BEST="$R/selection/armA/D1/best_config.json"
mapfile -t FROZEN < <("$PY" -c "import json,sys; print('\n'.join(json.load(open(sys.argv[1]))['hydra_override_args']))" "$BEST")
cd "$REPO_ROOT"
echo "Job ID: $SLURM_JOB_ID  Node: $SLURMD_NODENAME  variant: $VAR  commit: $(git rev-parse --short HEAD)"
nvidia-smi --query-gpu=name --format=csv,noheader
printf '  %s\n' "${FROZEN[@]}" "${EXTRA[@]}"
date
"$PY" -u scripts/forward/train/train_flow_matching.py \
    annotation=bloodplus_loop3 transforms=bloodplus paths=r12vC_D3 \
    vf=default_protocol_concat_loop3 data=protocol_concat \
    data.sample_rep="X_channel_standardized+X_scatter_standardized" \
    callbacks.slim_checkpoint=true \
    split.mode=in-distribution split.obs_column='"protocol_id"' split.unique_value_ids=0 \
    "${FROZEN[@]}" "${EXTRA[@]}" \
    training.num_training_steps=500000 training.valid_freq=50000 \
    callbacks.wandb_project_name="R1.2v_normpilot" \
    "hydra.run.dir=$R/logs/normpilot_${VAR}/hydra_run"
date
