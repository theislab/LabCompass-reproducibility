#!/bin/bash

#SBATCH --job-name=R1.2v_final
#SBATCH --output=R1.2v_final_%j.out
#SBATCH --error=R1.2v_final_%j.out
#SBATCH --partition=gpu_p
#SBATCH --qos=gpu_normal
#SBATCH --gres=gpu:1
#SBATCH --constraint=h100_80gb|b300
#SBATCH --cpus-per-task=6
#SBATCH --mem=320G
#SBATCH --nice=0
#SBATCH --time=1-00:00:00

# Referee comment R1.2.v, final version: one training of the frozen configuration on a final stage.
# Usage: sbatch R1.2v_final_train.sbatch <stage D1|D2|D3> <seed>
# Stages (paths r12vF_<stage>): D1 = paper D1; D2 = paper D2.5 (D2 and D2.5 merged); D3 = paper D3 + 259 +
# loop-3 proposals 270-275. Screen hold-out designs kept in training (as arm C). Settings as arm C (2M steps,
# batch normalisation, frozen arm A D1 configuration); only the training seed (reproducibility.seed) varies.
# Each seed is stored as its own "arm" F<seed>: checkpoints/finalF<seed>/<stage>, selection/armF<seed>/<stage>.

set -euo pipefail
STAGE=${1:?stage D1, D2 or D3}
SEED=${2:?seed}
if [ -n "${SLURM_JOB_ID:-}" ]; then
    SCRIPT_PATH="$(scontrol show job "$SLURM_JOB_ID" | awk -F= '/Command=/{print $2; exit}' | awk '{print $1}')"
else
    SCRIPT_PATH="${BASH_SOURCE[0]}"
fi
SCRIPT_DIR="$(cd "$(dirname "$SCRIPT_PATH")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/../../.." && pwd)"
[ -d "$REPO_ROOT/scripts" ] || { echo "ERROR: REPO_ROOT resolved to '$REPO_ROOT'" >&2; exit 1; }
export REPO_ROOT HYDRA_FULL_ERROR=1
export R12V_RUN_TAG="finalF${SEED}"
R="$REPO_ROOT/project_folder/revisions/R1.2_v_fixed_config"
PY=/home/icb/alessandro.palma/miniconda3/envs/sc_exp_design_12/bin/python
HP="$REPO_ROOT/forward/conditional_model/flow_matching/config/hparams_search/in_distribution_big.yaml"
BEST="$R/selection/armA/D1/best_config.json"
mapfile -t FROZEN < <("$PY" -c "import json,sys; print('\n'.join(json.load(open(sys.argv[1]))['hydra_override_args']))" "$BEST")
cd "$REPO_ROOT"
echo "Job ID: $SLURM_JOB_ID  Node: $SLURMD_NODENAME  stage: $STAGE  seed: $SEED  commit: $(git rev-parse --short HEAD)"
nvidia-smi --query-gpu=name --format=csv,noheader
date
"$PY" -u scripts/forward/train/train_flow_matching.py \
    annotation=bloodplus_loop3 transforms=bloodplus "paths=r12vF_${STAGE}" \
    vf=default_protocol_concat_loop3 data=protocol_concat \
    data.sample_rep="X_channel_standardized+X_scatter_standardized" \
    callbacks.slim_checkpoint=true \
    split.mode=in-distribution split.obs_column='"protocol_id"' split.unique_value_ids=0 \
    "${FROZEN[@]}" \
    reproducibility.seed=$SEED \
    callbacks.wandb_project_name="R1.2v_final_${STAGE}" \
    "hydra.run.dir=$R/logs/finalF${SEED}/${STAGE}/hydra_run"
date
"$PY" -u scripts/revisions/R1.2v_select_best.py \
    --summaries "$R/checkpoints/finalF${SEED}/${STAGE}/*/*_run_summary.json" \
    --hparams-yaml "$HP" --metric all_conditions_energy_distance --rule mean_last_k --k 3 --expect-runs 1 \
    --out-dir "$R/selection/armF${SEED}/${STAGE}"
date
