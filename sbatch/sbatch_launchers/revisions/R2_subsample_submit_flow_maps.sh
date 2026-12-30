#!/bin/bash
# Submit one flow-map distillation per design manifest (20 jobs), chained into N lanes so only N run at once.
# Usage: ./R2_subsample_submit_flow_maps.sh [--dry-run] [--lanes 6]

set -euo pipefail
DRY=0; LANES=6; GATE=0; SKIP=0
while [[ $# -gt 0 ]]; do
    case $1 in
        --dry-run) DRY=1; shift ;;
        --lanes)   LANES="$2"; shift 2 ;;
        --gate)    GATE=1; shift ;;   # run the first job alone; the rest start only if it succeeds
        --skip-existing) SKIP=1; shift ;;   # leave out (tag,step) cells that already hold a FlowMap pkl
        *) echo "unknown flag: $1" >&2; exit 1 ;;
    esac
done

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/../../.." && pwd)"
S="$REPO_ROOT/project_folder/revisions/R2_subsampling"
LAUNCHER="$SCRIPT_DIR/R2_subsample_distill_flow_map.sbatch"

TAGS=(N20_d0 N20_d1 N40_d0 N40_d1 N116_d0)
STEPS=(step0_screen step1_D1 step2_D3 step3_D3)

# one job per manifest; the two N116 forward seeds share a design set and so share this prior
JOBS=()
for tag in "${TAGS[@]}"; do
    for step in "${STEPS[@]}"; do
        m="$S/manifests/${tag}_${step}.json"
        if [ $DRY -eq 0 ] && [ ! -e "$m" ]; then
            echo "ERROR: manifest missing: $m" >&2; exit 1
        fi
        if [ $DRY -eq 0 ] && ! compgen -G "$S/priors/$tag/$step/*_FlowMatchingWithScore.pkl" > /dev/null; then
            echo "ERROR: teacher prior missing: $S/priors/$tag/$step" >&2; exit 1
        fi
        if [ $SKIP -eq 1 ] && compgen -G "$S/flow_maps/$tag/$step/*_FlowMap.pkl" > /dev/null; then
            echo "  skip (already distilled): $tag $step"
            continue
        fi
        JOBS+=("$tag $step")
    done
done

echo "${#JOBS[@]} flow-map jobs, ${LANES} lanes"
if [ $DRY -eq 1 ]; then
    i=0
    for j in "${JOBS[@]}"; do printf "  lane %d: %s\n" $((i % LANES)) "$j"; i=$((i+1)); done
    exit 0
fi

GATE_ID=""
if [ $GATE -eq 1 ]; then
    read -r tag step <<< "${JOBS[0]}"
    GATE_ID=$(sbatch --parsable "$LAUNCHER" "$tag" "$step")
    echo "submitted $GATE_ID  GATE  $tag $step  (the rest wait on it succeeding)"
    JOBS=("${JOBS[@]:1}")
fi

declare -a LAST
i=0
for j in "${JOBS[@]}"; do
    lane=$((i % LANES))
    read -r tag step <<< "$j"
    dep=""
    if [ -n "${LAST[$lane]:-}" ]; then
        dep="--dependency=afterany:${LAST[$lane]}"
    elif [ -n "$GATE_ID" ]; then
        dep="--dependency=afterok:$GATE_ID"
    fi
    # shellcheck disable=SC2086
    id=$(sbatch --parsable $dep "$LAUNCHER" "$tag" "$step")
    LAST[$lane]=$id
    echo "submitted $id  lane $lane  $tag $step ${dep:+(after ${LAST[$lane]})}"
    i=$((i+1))
done
