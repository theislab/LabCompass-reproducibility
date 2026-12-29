#!/bin/bash
# Submit the 24 trainings of the R2 subsampling / loop-replay experiment.
#
#   5 subsamples x 4 replay steps = 20, plus a second seed at N=116 for the training-noise floor = 24.
#
# Refuses to submit anything if a training file is missing, so a half-written data job cannot silently
# produce a half-run experiment. Pass --dry-run to print the matrix without submitting.

set -euo pipefail
DRY=""
[ "${1:-}" = "--dry-run" ] && DRY=1

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/../../.." && pwd)"
S="$REPO_ROOT/project_folder/revisions/R2_subsampling"
LAUNCH="$SCRIPT_DIR/R2_subsample_train.sbatch"

TAGS=(N20_d0 N20_d1 N40_d0 N40_d1 N116_d0)
STEPS=(step0_screen step1_D1 step2_D2p5 step3_D3)

if [ -z "$DRY" ]; then
    missing=0
    for t in "${TAGS[@]}"; do for s in "${STEPS[@]}"; do
        f="$S/manifests/${t}_${s}.json"
        [ -e "$f" ] || { echo "MISSING: $f"; missing=$((missing+1)); }
    done; done
    if [ "$missing" -gt 0 ]; then
        echo "ERROR: $missing manifest(s) missing; run R2_subsample_select.sbatch first." >&2
        exit 1
    fi
fi

n=0
for t in "${TAGS[@]}"; do
    for s in "${STEPS[@]}"; do
        seeds=(42)
        [ "$t" = "N116_d0" ] && seeds=(42 43)      # noise floor at the full screen
        for seed in "${seeds[@]}"; do
            n=$((n+1))
            if [ -n "$DRY" ]; then
                echo "[$n] $t $s seed=$seed"
            else
                sbatch "$LAUNCH" "$t" "$s" "$seed"
            fi
        done
    done
done
echo "$n job(s) $([ -n "$DRY" ] && echo listed || echo submitted)"
