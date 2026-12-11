#!/bin/bash

#SBATCH --job-name=R1.2v_eval
#SBATCH --output=R1.2v_eval_%j.out
#SBATCH --error=R1.2v_eval_%j.out
#SBATCH --partition=gpu_p
#SBATCH --qos=gpu_normal
#SBATCH --constraint=h100_80gb|b300
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=6
#SBATCH --mem=320G
#SBATCH --nice=0
#SBATCH --time=1-00:00:00

# R1.2.v: evaluate the frozen (arm B) and re-selected (arm A) forward models on the nine hold-out designs.
# Usage:  sbatch R1.2v_evaluate_holdout.sbatch [arms] [stages] [seeds] [out-subdir]
#   defaults: arms "A,B", all stages, seeds "0,1,2", output in holdout_evaluation.
#   Give a different out-subdir when evaluating part of the experiment, so that an earlier partial run is
#   not overwritten; R1.2v_plot_holdout.py can read several directories at once. By default the job refuses to run unless every arm and
#   stage of the experiment has a selection, because the protocol evaluates the hold-out only once all
#   trainings are finished. Pass PARTIAL=1 to override for a deliberate partial check.
#
# The hold-out designs were not used for training, validation or selection in either arm, and the
# classifier was retrained without them. Reads models and data read-only; writes only to the output dir.

set -euo pipefail
ARMS=${1:-A,B}
STAGES=${2:-D1,D2,D2p5,D3,D4}
SEEDS=${3:-0,1,2}
OUTSUB=${4:-holdout_evaluation}
# TESTSET=lpho015 evaluates the post-hoc LPHO015 test set (17 designs) instead of the 9 screen hold-outs.
# TESTSET=loop4 (final version): loop-4 proposals 261-269 + controls 276, 278 from the same file; the
# loop-3 proposals 270-275 are training data at the final stage D3. NN baseline from nn_baseline_table_final.csv, with
# the measured cells taken from the final D3 training file (superset of every stage's designs, 270-275 included).
TESTSET=${TESTSET:-screen}
DESIGN_ARGS=()

if [ -n "${SLURM_JOB_ID:-}" ]; then
    SCRIPT_PATH="$(scontrol show job "$SLURM_JOB_ID" | awk -F= '/Command=/{print $2; exit}' | awk '{print $1}')"
else
    SCRIPT_PATH="${BASH_SOURCE[0]}"
fi
SCRIPT_DIR="$(cd "$(dirname "$SCRIPT_PATH")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/../../.." && pwd)"
[ -d "$REPO_ROOT/scripts" ] || { echo "ERROR: REPO_ROOT resolved to '$REPO_ROOT'" >&2; exit 1; }
export REPO_ROOT
PF="$REPO_ROOT/project_folder"
R="$PF/revisions/R1.2_v_fixed_config"
PY=/home/icb/alessandro.palma/miniconda3/envs/sc_exp_design_12/bin/python
CLF="$R/classifier/checkpoints/2026-12-04_12-45-57/copper-glitter-1_TargetPredictionModel.pkl"
[ -f "$CLF" ] || { echo "ERROR: classifier not found at $CLF" >&2; exit 1; }

if [ "$TESTSET" = "lpho015" ] || [ "$TESTSET" = "loop4" ]; then
    TEST_H5AD="$R/data/test_lpho015/adata_prospective.h5ad"
    BANDS_CSV="$R/data/test_lpho015/bands_lpho015.csv"
else
    TEST_H5AD="$R/data/test/adata_holdout.h5ad"
    BANDS_CSV="$R/holdout_final/seed_0/proposed_holdout.csv"
fi
[ -f "$TEST_H5AD" ] || { echo "ERROR: test file not found at $TEST_H5AD" >&2; exit 1; }
[ -f "$BANDS_CSV" ] || { echo "ERROR: bands file not found at $BANDS_CSV" >&2; exit 1; }

# NN=1 adds the nearest-neighbour baseline (LPHO015 test set only): measured cells of the nearest training
# design per stage, from the D4 paper file (a superset of every stage's training designs, nine included).
NN_ARGS=()
if [ "${NN:-0}" = "1" ]; then
    [ "$TESTSET" = "screen" ] && { echo "ERROR: NN=1 is only set up for the LPHO015 test sets" >&2; exit 1; }
    NN_ARGS=(--nn-table "$R/data/test_lpho015/nn_baseline_table.csv"
             --nn-source-h5ad "$PF/output/loops/data/loop4/replicate/adata_full.h5ad")
fi
if [ "$TESTSET" = "loop4" ]; then
    DESIGN_ARGS=(--designs 261,262,263,264,265,266,267,268,269,276,278)
    if [ "${NN:-0}" = "1" ]; then
        NN_ARGS=(--nn-table "$R/data/test_lpho015/nn_baseline_table_final.csv"
                 --nn-source-h5ad "$R/data_final/D3/adata_train.h5ad")
        for f in "${NN_ARGS[1]}" "${NN_ARGS[3]}"; do [ -f "$f" ] || { echo "ERROR: $f missing" >&2; exit 1; }; done
    fi
fi

COMPLETE="--require-complete"
[ "${PARTIAL:-0}" = "1" ] && COMPLETE=""

echo "test set: $TESTSET  ($TEST_H5AD)"
echo "Job ID: ${SLURM_JOB_ID:-none}  arms: $ARMS  stages: $STAGES  seeds: $SEEDS  partial: ${PARTIAL:-0}  out: $OUTSUB"
echo "commit: $(cd "$REPO_ROOT" && git rev-parse --short HEAD)"
date
"$PY" -u "$REPO_ROOT/scripts/revisions/R1.2v_evaluate_holdout.py" \
    --root "$R" \
    --test-h5ad "$TEST_H5AD" \
    --bands-csv "$BANDS_CSV" \
    --classifier "$CLF" \
    --arms "$ARMS" --stages "$STAGES" --seeds "$SEEDS" \
    $COMPLETE "${NN_ARGS[@]}" "${DESIGN_ARGS[@]}" \
    --out-dir "$R/$OUTSUB"
date
