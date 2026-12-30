#!/bin/bash
# Loss-guided generation for every (tag, step, target cell type) of the R2 loop-replay experiment.
#
# The cell types per step are the ones the real loop proposed at that point, so each run is asked
# to rediscover designs that were actually made next and then held out of the manifest:
#   step0_screen  late_MgkPro                      -> 210
#   step1_D1      late_MgkPro, EryPro              -> 239,240,248 / 241,242,249
#   step2_D3      CD16Mono                         -> 272,273
#   step3_D3      late_MgkPro, EryPro, CD16Mono    -> 261,263 / 266 / 267,268
# (Loop 4's "Mgk-Ery" designs were generated against late_MgkPro; Mgk-Ery is the evaluation label.)
#
# 7 runs per tag x 5 tags = 35 jobs.
# Usage: ./R2_subsample_submit_generate.sh [--dry-run] [--lanes 10] [--skip-existing] [--gate]

set -euo pipefail
DRY=0; LANES=10; GATE=0; SKIP=0
while [[ $# -gt 0 ]]; do
    case $1 in
        --dry-run)       DRY=1; shift ;;
        --lanes)         LANES="$2"; shift 2 ;;
        --gate)          GATE=1; shift ;;
        --skip-existing) SKIP=1; shift ;;
        *) echo "unknown flag: $1" >&2; exit 1 ;;
    esac
done

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/../../.." && pwd)"
S="$REPO_ROOT/project_folder/revisions/R2_subsampling"
LAUNCHER="$SCRIPT_DIR/R2_subsample_generate.sbatch"

TAGS=(N20_d0 N20_d1 N40_d0 N40_d1 N116_d0)
declare -A CTS=(
    [step0_screen]="late_MgkPro"
    [step1_D1]="late_MgkPro EryPro"
    [step2_D3]="CD16Mono"
    [step3_D3]="late_MgkPro EryPro CD16Mono"
)
STEPS=(step0_screen step1_D1 step2_D3 step3_D3)

JOBS=()
for tag in "${TAGS[@]}"; do
    for step in "${STEPS[@]}"; do
        for ct in ${CTS[$step]}; do
            if [ $DRY -eq 0 ]; then
                compgen -G "$S/priors/$tag/$step/*_FlowMatchingWithScore.pkl" > /dev/null \
                    || { echo "ERROR: prior missing for $tag $step" >&2; exit 1; }
                compgen -G "$S/flow_maps/$tag/$step/*_FlowMap.pkl" > /dev/null \
                    || { echo "ERROR: flow map missing for $tag $step" >&2; exit 1; }
            fi
            if [ $SKIP -eq 1 ] && compgen -G "$S/generated/$tag/$step/$ct/*/candidates.csv" > /dev/null; then
                echo "  skip (already generated): $tag $step $ct"
                continue
            fi
            JOBS+=("$tag $step $ct")
        done
    done
done

echo "${#JOBS[@]} generation jobs, ${LANES} lanes"
if [ $DRY -eq 1 ]; then
    i=0
    for j in "${JOBS[@]}"; do printf "  lane %d: %s\n" $((i % LANES)) "$j"; i=$((i+1)); done
    exit 0
fi

GATE_ID=""
if [ $GATE -eq 1 ]; then
    read -r tag step ct <<< "${JOBS[0]}"
    GATE_ID=$(sbatch --parsable "$LAUNCHER" "$tag" "$step" "$ct")
    echo "submitted $GATE_ID  GATE  $tag $step $ct  (the rest wait on it succeeding)"
    JOBS=("${JOBS[@]:1}")
fi

declare -a LAST
i=0
for j in "${JOBS[@]}"; do
    lane=$((i % LANES))
    read -r tag step ct <<< "$j"
    dep=""
    if [ -n "${LAST[$lane]:-}" ]; then
        dep="--dependency=afterany:${LAST[$lane]}"
    elif [ -n "$GATE_ID" ]; then
        dep="--dependency=afterok:$GATE_ID"
    fi
    # shellcheck disable=SC2086
    id=$(sbatch --parsable $dep "$LAUNCHER" "$tag" "$step" "$ct")
    LAST[$lane]=$id
    echo "submitted $id  lane $lane  $tag $step $ct"
    i=$((i+1))
done
