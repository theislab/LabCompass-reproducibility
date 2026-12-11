#!/bin/bash

#SBATCH --job-name=R1.2v_figs
#SBATCH --output=project_folder/revisions/R1.2_v_fixed_config/logs/slurm/R1.2v_figs_%j.out
#SBATCH --error=project_folder/revisions/R1.2_v_fixed_config/logs/slurm/R1.2v_figs_%j.out
#SBATCH --partition=cpu_p
#SBATCH --qos=cpu_normal
#SBATCH --cpus-per-task=2
#SBATCH --mem=16G
#SBATCH --nice=0
#SBATCH --time=00:40:00

# Referee comment R1.2.v, final experiment: semantic metrics per training seed, average over seeds, figures, NN table.
# Submit from the repository root (log path is relative). Reads final_evaluation/; writes final_evaluation/combined/.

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
cd "$REPO_ROOT"
PY=/home/icb/alessandro.palma/miniconda3/envs/sc_exp_design_12/bin/python
echo "Job ID: $SLURM_JOB_ID  Node: $SLURMD_NODENAME"
set -e
S=scripts/revisions
EV=project_folder/revisions/R1.2_v_fixed_config/final_evaluation
CW=project_folder/revisions/R1.1_donors/R1.1_design_crosswalk_DRAFT.xlsx
OOD=project_folder/revisions/R1.2_v_fixed_config/design_distances/ood_final_testset.csv
TEST=261,262,263,264,265,266,267,268,269
C=$EV/combined
for A in F42 F43 F44; do
    "$PY" -u $S/R1.2v_semantic_metrics.py --eval-dir $EV --crosswalk $CW --model-arm $A --nn-arm NN-C --out-subdir semantic_$A
done
"$PY" -u $S/R1.2v_combine_training_seeds.py --eval-dir $EV
OODSET="$("$PY" -c "import pandas as pd; print(pd.read_csv('$OOD').set.iloc[0])")"
PD=(--eval-dir $C --arm F --ood-csv $OOD --ood-set "$OODSET" --stages D1,D2,D3 --se --err-label "standard error over 3 training seeds"
    --panel-metrics aitchison,jensen_shannon,target_fraction_abs_error,ct_energy_distance,ct_marker_w1)
"$PY" -u $S/R1.2v_plot_per_design.py "${PD[@]}" --designs $TEST --name per_design
"$PY" -u $S/R1.2v_plot_per_design.py "${PD[@]}" --designs 276,278 --name controls \
    --panel-metrics aitchison,jensen_shannon,ct_energy_distance,ct_marker_w1 \
    --heat-metrics aitchison,jensen_shannon,total_variation,ct_energy_distance,ct_marker_w1
MET=aitchison,jensen_shannon,total_variation,target_fraction_abs_error,ct_energy_distance,ct_marker_w1
"$PY" -u $S/R1.2v_plot_holdout.py --eval-dir $C --extra $C/semantic/per_design_semantic.csv --arms F \
    --stages D1,D2,D3 --designs $TEST --spread none --metrics $MET --scale linear --no-noise-floor --name median_curves
"$PY" -u $S/R1.2v_plot_holdout.py --eval-dir $C --extra $C/semantic/per_design_semantic.csv --arms F \
    --stages D1,D2,D3 --designs $TEST --spread none --metrics $MET --relative-to D1 --name median_change_from_D1
"$PY" -u $S/R1.2v_plot_holdout.py --eval-dir $C --extra $C/semantic/per_design_semantic.csv --arms F,NN-C \
    --stages D1,D2,D3 --designs $TEST --spread none --metrics $MET --scale linear --no-noise-floor --name median_curves_vs_nn
"$PY" -u $S/R1.2v_final_presentation.py --eval-dir $EV --designs $TEST
date
