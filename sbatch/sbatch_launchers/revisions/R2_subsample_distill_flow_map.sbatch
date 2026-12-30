#!/bin/bash

#SBATCH --job-name=R2_subfmap
#SBATCH --output=R2_subfmap_%j.out
#SBATCH --error=R2_subfmap_%j.out
#SBATCH --partition=gpu_p
#SBATCH --qos=gpu_normal
#SBATCH --gres=gpu:1
#SBATCH --constraint=h100_80gb|b300
#SBATCH --cpus-per-task=6
#SBATCH --mem=320G
#SBATCH --nice=0
#SBATCH --time=12:00:00

# Referee comment R2 (final point): one protocol-prior flow per design subset of the loop-replay
# experiment. The prior must encode only the designs its paired forward model saw, otherwise every
# small-screen run samples from a protocol distribution shaped by all 163 designs - the leak the
# experiment exists to rule out. One prior per manifest; the two N116 runs share a design set and
# so share a prior. 20 manifests, 20 priors.
#
# Usage: sbatch R2_subsample_distill_flow_map.sbatch <tag N20_d0|...> <step step0_screen|...> [seed]

set -euo pipefail
TAG=${1:?tag, e.g. N20_d0}
STEP=${2:?step, e.g. step0_screen}
SEED=${3:-42}
if [ -n "${SLURM_JOB_ID:-}" ]; then
    SCRIPT_PATH="$(scontrol show job "$SLURM_JOB_ID" | awk -F= '/Command=/{print $2; exit}' | awk '{print $1}')"
else
    SCRIPT_PATH="${BASH_SOURCE[0]}"
fi
SCRIPT_DIR="$(cd "$(dirname "$SCRIPT_PATH")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/../../.." && pwd)"
[ -d "$REPO_ROOT/scripts" ] || { echo "ERROR: REPO_ROOT resolved to '$REPO_ROOT'" >&2; exit 1; }
export REPO_ROOT HYDRA_FULL_ERROR=1

S="$REPO_ROOT/project_folder/revisions/R2_subsampling"
PY=/home/icb/alessandro.palma/miniconda3/envs/sc_exp_design_12/bin/python
MANIFEST="$S/manifests/${TAG}_${STEP}.json"
[ -e "$MANIFEST" ] || { echo "ERROR: manifest missing: $MANIFEST" >&2; exit 1; }

cd "$REPO_ROOT"
echo "Job ID: ${SLURM_JOB_ID:-none}  Node: ${SLURMD_NODENAME:-none}  tag: $TAG  step: $STEP  seed: $SEED  commit: $(git rev-parse --short HEAD)"
echo "design manifest: $MANIFEST ($("$PY" -c "import json,sys; print(len(json.load(open(sys.argv[1]))['designs']))" "$MANIFEST") designs)"
nvidia-smi --query-gpu=name --format=csv,noheader
date
"$PY" -u scripts/revisions/R2_subsample_distill_flow_map.py --tag "$TAG" --step "$STEP" --seed "$SEED"
date
