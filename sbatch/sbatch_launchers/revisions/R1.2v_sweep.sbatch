#!/bin/bash

#SBATCH --job-name=R1.2v_sweep
#SBATCH --output=R1.2v_sweep_%j.out
#SBATCH --error=R1.2v_sweep_%j.out
#SBATCH --partition=cpu_p
#SBATCH --qos=cpu_normal
#SBATCH --cpus-per-task=2
#SBATCH --mem=16G
#SBATCH --nice=0
#SBATCH --time=1-00:00:00

# Referee comment R1.2.v (frozen vs re-selected forward-model configuration).
# Usage:  sbatch R1.2v_sweep.sbatch <arm> <stage>
#   arm A (re-selected): 15-trial random search on <stage> (D1, D2, D2p5, D3, D4), then automatic selection.
#   arm B (frozen):      one training on <stage> with the configuration selected by arm A on D1.
#   arm C (frozen, nine screen hold-out designs kept in training): as arm B, on the data_armC stage files
#                        (paths r12vC_<stage>); evaluated on the LPHO015 designs only.
# This job only drives the trainings: each trial is its own GPU job (submitit, same resources as the
# paper's searches). Search space and settings as the paper's Loop 3 searches (in_distribution_big,
# 15-parameter input), except: 15 trials instead of 25, a fixed sampler seed (the same 15 candidate
# configurations at every stage), slim checkpoints, and hold-out-free training files.
# All 15 trials are submitted at once as one array, so if this driver job hits its time limit the trainings
# keep running; selection reads the run summaries on disk and can be re-run on its own (R1.2v_select_best.py).

set -euo pipefail
ARM=${1:?arm A or B}
STAGE=${2:?stage D1, D2, D2p5, D3 or D4}
N_TRIALS=15
SAMPLER_SEED=0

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
TRAIN="$REPO_ROOT/scripts/forward/train/train_flow_matching.py"
HP="$REPO_ROOT/forward/conditional_model/flow_matching/config/hparams_search/in_distribution_big.yaml"
export HYDRA_FULL_ERROR=1
export R12V_RUN_TAG="arm${ARM}"
PATHS_PREFIX=r12v
[ "$ARM" = "C" ] && PATHS_PREFIX=r12vC
cd "$REPO_ROOT"
echo "Job ID: $SLURM_JOB_ID  arm: $ARM  stage: $STAGE  repo: $REPO_ROOT  commit: $(git rev-parse --short HEAD)"
date

# settings shared by both arms (as sweep_cfm_loops.sbatch, Loop 3 branch)
COMMON=(
    annotation=bloodplus_loop3
    transforms=bloodplus
    "paths=${PATHS_PREFIX}_${STAGE}"
    vf=default_protocol_concat_loop3
    data=protocol_concat
    data.sample_rep="X_channel_standardized+X_scatter_standardized"
    callbacks.slim_checkpoint=true
    split.mode=in-distribution
    split.obs_column='"protocol_id"'
    split.unique_value_ids=0
)
SEL="$R/selection/arm${ARM}/${STAGE}"

case $ARM in
  A)
    "$PY" -u "$TRAIN" --multirun \
        +launcher=slurm_fast \
        +hparams_search=in_distribution_big \
        hydra.sweeper.n_trials=$N_TRIALS \
        hydra.sweeper.n_jobs=$N_TRIALS \
        hydra.sweeper.sampler.seed=$SAMPLER_SEED \
        hydra.launcher.array_parallelism=$N_TRIALS \
        "hydra.sweep.dir=$R/logs/armA/${STAGE}/hydra_sweep" \
        "${COMMON[@]}" \
        callbacks.wandb_project_name="R1.2v_armA_${STAGE}" \
        || echo "multirun exited non-zero: the optuna sweeper re-raises the exception of any failed trial \
(the resnet + none configurations) after all trials have run. The completed trials have written their run \
summaries, so selection continues over those."
    date
    "$PY" -u "$REPO_ROOT/scripts/revisions/R1.2v_select_best.py" \
        --summaries "$R/checkpoints/armA/${STAGE}/*/*_run_summary.json" \
        --hparams-yaml "$HP" --metric all_conditions_energy_distance --rule mean_last_k --k 3 --expect-runs $N_TRIALS \
        --out-dir "$SEL"
    ;;
  B|C)
    BEST="$R/selection/armA/D1/best_config.json"
    [ -f "$BEST" ] || { echo "no arm A D1 selection at $BEST"; exit 1; }
    mapfile -t FROZEN < <("$PY" -c "import json,sys; print('\n'.join(json.load(open(sys.argv[1]))['hydra_override_args']))" "$BEST")
    echo "frozen configuration from $BEST:"; printf '  %s\n' "${FROZEN[@]}"
    "$PY" -u "$TRAIN" --multirun \
        +launcher=slurm_fast \
        "hydra.sweep.dir=$R/logs/arm${ARM}/${STAGE}/hydra_sweep" \
        "${COMMON[@]}" \
        "${FROZEN[@]}" \
        callbacks.wandb_project_name="R1.2v_arm${ARM}_${STAGE}"
    date
    "$PY" -u "$REPO_ROOT/scripts/revisions/R1.2v_select_best.py" \
        --summaries "$R/checkpoints/arm${ARM}/${STAGE}/*/*_run_summary.json" \
        --hparams-yaml "$HP" --metric all_conditions_energy_distance --rule mean_last_k --k 3 --expect-runs 1 \
        --out-dir "$SEL"
    ;;
  *)
    echo "unknown arm $ARM"; exit 1 ;;
esac
date
