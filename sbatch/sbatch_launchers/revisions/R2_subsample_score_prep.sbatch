#!/bin/bash
#SBATCH --job-name=R2_scoreprep
#SBATCH --output=R2_scoreprep_%j.out
#SBATCH --error=R2_scoreprep_%j.out
#SBATCH --partition=cpu_p
#SBATCH --qos=cpu_normal
#SBATCH --cpus-per-task=2
#SBATCH --mem=16G
#SBATCH --nice=0
#SBATCH --time=00:30:00

# Builds models.json and the per-(tag,step) NN baseline table for the R2 subsampling forward scoring.
# Reads design parameter tables only; writes to project_folder/revisions/R2_subsampling/scoring.
set -euo pipefail
if [ -n "${SLURM_JOB_ID:-}" ]; then
    SCRIPT_PATH="$(scontrol show job "$SLURM_JOB_ID" | awk -F= '/Command=/{print $2; exit}' | awk '{print $1}')"
else
    SCRIPT_PATH="${BASH_SOURCE[0]}"
fi
SCRIPT_DIR="$(cd "$(dirname "$SCRIPT_PATH")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/../../.." && pwd)"
[ -d "$REPO_ROOT/scripts" ] || { echo "ERROR: REPO_ROOT resolved to '$REPO_ROOT'" >&2; exit 1; }
export REPO_ROOT
cd "$REPO_ROOT"
PY=/home/icb/alessandro.palma/miniconda3/envs/sc_exp_design_12/bin/python
echo "Job ID: ${SLURM_JOB_ID:-none}  commit: $(git rev-parse --short HEAD)"
date
"$PY" -u scripts/revisions/R2_subsample_score_prep.py
date
