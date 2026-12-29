#!/bin/bash
#SBATCH --job-name=R2_chkstage
#SBATCH --output=R2_chkstage_%j.out
#SBATCH --error=R2_chkstage_%j.out
#SBATCH --partition=cpu_p
#SBATCH --qos=cpu_normal
#SBATCH --cpus-per-task=2
#SBATCH --mem=64G
#SBATCH --time=00:20:00

# Verify which designs each R1.2.v final-stage training file actually contains, before building the
# subsampling replay on top of them.

if [ -n "${SLURM_JOB_ID:-}" ]; then
    SCRIPT_PATH="$(scontrol show job "$SLURM_JOB_ID" | awk -F= '/Command=/{print $2; exit}' | awk '{print $1}')"
else
    SCRIPT_PATH="${BASH_SOURCE[0]}"
fi
SCRIPT_DIR="$(cd "$(dirname "$SCRIPT_PATH")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/../../.." && pwd)"
[ -d "$REPO_ROOT/scripts" ] || { echo "ERROR: REPO_ROOT resolved to '$REPO_ROOT'" >&2; exit 1; }
PY=/home/icb/alessandro.palma/miniconda3/envs/sc_exp_design_12/bin/python
date
"$PY" -u "$REPO_ROOT/scripts/revisions/R2_check_stage_contents.py"
date
