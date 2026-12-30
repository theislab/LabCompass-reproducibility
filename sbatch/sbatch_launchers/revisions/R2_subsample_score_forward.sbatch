#!/bin/bash
#SBATCH --job-name=R2_scorefwd
#SBATCH --output=R2_scorefwd_%j.out
#SBATCH --error=R2_scorefwd_%j.out
#SBATCH --partition=gpu_p
#SBATCH --qos=gpu_normal
#SBATCH --constraint=h100_80gb|b300
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=6
#SBATCH --mem=320G
#SBATCH --nice=0
#SBATCH --time=1-00:00:00

# Forward scoring of the R2 subsampling / loop-replay models on the loop-4 test set
# (261-269, 276, 278), with the nearest-neighbour baseline of each model's own training subset.
# Uses R1.2v_evaluate_holdout.py unchanged except for --models-json, so the metrics are the
# same code and the same scale as the R1.2.v evaluation.
#
# Run in chunks (CHUNK=0..3): a transient filesystem error on one model otherwise discards the
# whole run, since the script writes its tables only at the end. One chunk is one or two subsets;
# the NN baseline and noise floor are recomputed per chunk and are identical across them.
#
# Usage: sbatch R2_subsample_score_forward.sbatch [seeds] [out-subdir]   (CHUNK=n to select a chunk)
set -euo pipefail
SEEDS=${1:-0,1,2}
CHUNK=${CHUNK:-}
OUTSUB=${2:-forward_evaluation${CHUNK:+_chunk$CHUNK}}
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
S="$PF/revisions/R2_subsampling"
PY=/home/icb/alessandro.palma/miniconda3/envs/sc_exp_design_12/bin/python

CLF="$R/classifier/checkpoints/2026-12-04_12-45-57/copper-glitter-1_TargetPredictionModel.pkl"
TEST_H5AD="$R/data/test_lpho015/adata_prospective.h5ad"
BANDS_CSV="$R/data/test_lpho015/bands_lpho015.csv"
MODELS="$S/scoring/models${CHUNK:+_chunk$CHUNK}.json"
NN_TABLE="$S/scoring/nn_baseline_table_r2.csv"
NN_SRC="$R/data_final/D3/adata_train.h5ad"
for f in "$CLF" "$TEST_H5AD" "$BANDS_CSV" "$MODELS" "$NN_TABLE" "$NN_SRC"; do
    [ -f "$f" ] || { echo "ERROR: missing $f" >&2; exit 1; }
done

cd "$REPO_ROOT"
echo "Job ID: ${SLURM_JOB_ID:-none}  Node: ${SLURMD_NODENAME:-none}  seeds: $SEEDS  commit: $(git rev-parse --short HEAD)"
echo "models: $("$PY" -c "import json,sys; print(len(json.load(open(sys.argv[1]))))" "$MODELS")"
nvidia-smi --query-gpu=name --format=csv,noheader
date
"$PY" -u "$REPO_ROOT/scripts/revisions/R1.2v_evaluate_holdout.py" \
    --root "$R" \
    --models-json "$MODELS" \
    --test-h5ad "$TEST_H5AD" \
    --bands-csv "$BANDS_CSV" \
    --classifier "$CLF" \
    --designs 261,262,263,264,265,266,267,268,269,276,278 \
    --nn-table "$NN_TABLE" --nn-source-h5ad "$NN_SRC" \
    --seeds "$SEEDS" \
    --out-dir "$S/$OUTSUB"
date
