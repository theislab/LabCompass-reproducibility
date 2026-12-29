#!/bin/bash

#SBATCH --job-name=R2_subtrain
#SBATCH --output=R2_subtrain_%j.out
#SBATCH --error=R2_subtrain_%j.out
#SBATCH --partition=gpu_p
#SBATCH --qos=gpu_normal
#SBATCH --gres=gpu:1
#SBATCH --constraint=h100_80gb|b300
#SBATCH --cpus-per-task=6
#SBATCH --mem=320G
#SBATCH --nice=0
#SBATCH --time=1-00:00:00

# Referee comment R2 (final point): one training of the frozen configuration on one (subsample, replay step).
# Usage: sbatch R2_subsample_train.sbatch <tag N20_d0|...> <step step0_screen|step1_D1|step2_D3|step3_D3> <seed>
# Configuration is identical to the R1.2.v final run (frozen arm A D1 configuration, 2M steps, batch
# normalisation, screen hold-out designs kept in training); only the training file and the seed differ.

set -euo pipefail
TAG=${1:?tag, e.g. N20_d0}
STEP=${2:?step, e.g. step0_screen}
SEED=${3:?seed}
if [ -n "${SLURM_JOB_ID:-}" ]; then
    SCRIPT_PATH="$(scontrol show job "$SLURM_JOB_ID" | awk -F= '/Command=/{print $2; exit}' | awk '{print $1}')"
else
    SCRIPT_PATH="${BASH_SOURCE[0]}"
fi
SCRIPT_DIR="$(cd "$(dirname "$SCRIPT_PATH")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/../../.." && pwd)"
[ -d "$REPO_ROOT/scripts" ] || { echo "ERROR: REPO_ROOT resolved to '$REPO_ROOT'" >&2; exit 1; }
export REPO_ROOT HYDRA_FULL_ERROR=1
export R2SUB_TAG="$TAG" R2SUB_STEP="$STEP"

R="$REPO_ROOT/project_folder/revisions/R1.2_v_fixed_config"
S="$REPO_ROOT/project_folder/revisions/R2_subsampling"
PY=/home/icb/alessandro.palma/miniconda3/envs/sc_exp_design_12/bin/python
HP="$REPO_ROOT/forward/conditional_model/flow_matching/config/hparams_search/in_distribution_big.yaml"
BEST="$R/selection/armA/D1/best_config.json"

# the original stage file each replay step reads; the designs are filtered from it at load time
case "$STEP" in
    step0_screen|step1_D1) SOURCE="$R/data_armC/D1/adata_train.h5ad" ;;
    step2_D2p5)            SOURCE="$R/data_armC/D2.5/adata_train.h5ad" ;;   # superseded
    step2_D3)              SOURCE="$R/data_final/D3/adata_train.h5ad" ;;
    step3_D3)              SOURCE="$R/data_final/D3/adata_train.h5ad" ;;
    *) echo "ERROR: unknown step '$STEP'" >&2; exit 1 ;;
esac
MANIFEST="$S/manifests/${TAG}_${STEP}.json"
[ -e "$SOURCE" ] || { echo "ERROR: stage file missing: $SOURCE" >&2; exit 1; }
[ -e "$MANIFEST" ] || { echo "ERROR: manifest missing: $MANIFEST" >&2; exit 1; }
export R2SUB_SOURCE="$SOURCE"

mapfile -t FROZEN < <("$PY" -c "import json,sys; print('\n'.join(json.load(open(sys.argv[1]))['hydra_override_args']))" "$BEST")
cd "$REPO_ROOT"
echo "Job ID: $SLURM_JOB_ID  Node: $SLURMD_NODENAME  tag: $TAG  step: $STEP  seed: $SEED  commit: $(git rev-parse --short HEAD)"
echo "stage file: $SOURCE"
echo "design manifest: $MANIFEST ($("$PY" -c "import json,sys; print(len(json.load(open(sys.argv[1]))['designs']))" "$MANIFEST") designs)"
nvidia-smi --query-gpu=name --format=csv,noheader
date
"$PY" -u scripts/forward/train/train_flow_matching.py \
    annotation=bloodplus_loop3 transforms=bloodplus paths=r2sub \
    vf=default_protocol_concat_loop3 data=protocol_concat \
    data.sample_rep="X_channel_standardized+X_scatter_standardized" \
    +data.keep_designs_json="$MANIFEST" \
    callbacks.slim_checkpoint=true \
    split.mode=in-distribution split.obs_column='"protocol_id"' split.unique_value_ids=0 \
    "${FROZEN[@]}" \
    reproducibility.seed=$SEED \
    callbacks.wandb_project_name="R2_subsample_${TAG}_${STEP}" \
    "hydra.run.dir=$S/logs/${TAG}/${STEP}/hydra_run_seed${SEED}"
date
"$PY" -u scripts/revisions/R1.2v_select_best.py \
    --summaries "$S/checkpoints/${TAG}/${STEP}/*/*_run_summary.json" \
    --hparams-yaml "$HP" --metric all_conditions_energy_distance --rule mean_last_k --k 3 --expect-runs 1 \
    --out-dir "$S/selection/${TAG}/${STEP}"
date
