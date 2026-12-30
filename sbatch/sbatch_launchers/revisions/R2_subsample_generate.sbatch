#!/bin/bash
#SBATCH --job-name=R2_subgen
#SBATCH --output=R2_subgen_%j.out
#SBATCH --error=R2_subgen_%j.out
#SBATCH --partition=gpu_p
#SBATCH --qos=gpu_normal
#SBATCH --constraint=h100_80gb|b300
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=6
#SBATCH --mem=320G
#SBATCH --nice=0
#SBATCH --time=12:00:00

# Loss-guided generation for one (tag, step, target cell type) of the R2 loop-replay experiment.
# Each model is paired with the prior trained on its own design subset, so a small-screen run
# samples only from the protocol distribution it actually saw.
#
# The configuration is fixed, not swept, and is copied from a published Loop-1 inverse run
# (unconstrained arm, reciprocal scheduler lmax=5, N=100, 100 sampling steps, 350 forward passes
# per sample); only the checkpoints change between runs.
#
# Usage: sbatch R2_subsample_generate.sbatch <tag> <step> <cell_type>
set -euo pipefail
TAG=${1:?tag, e.g. N20_d0}
STEP=${2:?step, e.g. step0_screen}
CT=${3:?target cell type, e.g. late_MgkPro}
if [ -n "${SLURM_JOB_ID:-}" ]; then
    SCRIPT_PATH="$(scontrol show job "$SLURM_JOB_ID" | awk -F= '/Command=/{print $2; exit}' | awk '{print $1}')"
else
    SCRIPT_PATH="${BASH_SOURCE[0]}"
fi
SCRIPT_DIR="$(cd "$(dirname "$SCRIPT_PATH")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/../../.." && pwd)"
[ -d "$REPO_ROOT/scripts" ] || { echo "ERROR: REPO_ROOT resolved to '$REPO_ROOT'" >&2; exit 1; }
export REPO_ROOT HYDRA_FULL_ERROR=1
PF="$REPO_ROOT/project_folder"
S="$PF/revisions/R2_subsampling"
PY=/home/icb/alessandro.palma/miniconda3/envs/sc_exp_design_12/bin/python

FWD=$("$PY" -c "
import json,sys
m=json.load(open('$S/scoring/models.json'))
c=[x for x in m if x['tag']=='$TAG' and x['step']=='$STEP']
c.sort(key=lambda x:x['seed'])
print(c[0]['checkpoint'])")
PRIOR=$(ls "$S/priors/$TAG/$STEP"/*_FlowMatchingWithScore.pkl | head -1)
FMAP=$(ls "$S/flow_maps/$TAG/$STEP"/*_FlowMap.pkl | head -1)
for f in "$FWD" "$PRIOR" "$FMAP"; do [ -f "$f" ] || { echo "ERROR: missing $f" >&2; exit 1; }; done
DUMP="$S/generated/$TAG/$STEP"

cd "$REPO_ROOT"
echo "Job ID: ${SLURM_JOB_ID:-none}  Node: ${SLURMD_NODENAME:-none}  tag: $TAG  step: $STEP  target: $CT"
echo "forward: $FWD"
echo "prior  : $PRIOR"
echo "flowmap: $FMAP"
nvidia-smi --query-gpu=name --format=csv,noheader
date
"$PY" -u scripts/inverse/experiment/run_inverse_experiment.py \
    annotation=bloodplus_loop3 \
    paths=loop4_replicate \
    paths.perturbation_prediction_path="$FWD" \
    paths.prior_flow_path="$PRIOR" \
    paths.prior_flow_map_path="$FMAP" \
    paths.dump_dir="$DUMP" \
    constraints=default \
    scheduler=reciprocal scheduler.scheduler_kwargs.lmax=5.0 \
    sampling.target_cell_type="$CT" \
    sampling.N=100 \
    sampling.num_time_steps=100 \
    sampling.query_pure_cell_types=True \
    sampling.mask_gradients=False
date
