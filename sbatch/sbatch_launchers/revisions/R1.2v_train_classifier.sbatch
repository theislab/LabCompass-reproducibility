#!/bin/bash

#SBATCH --job-name=R1.2v_clf
#SBATCH --output=R1.2v_clf_%j.out
#SBATCH --error=R1.2v_clf_%j.out
#SBATCH --partition=gpu_p
#SBATCH --qos=gpu_normal
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=128G
#SBATCH --nice=0
#SBATCH --time=12:00:00

# Referee comment R1.2.v: retrain the evaluation classifier without the nine hold-out designs.
# Same configuration as easy-monkey-341 (recovered from its wandb run, saved next to the outputs);
# no hyperparameter search. Steps: (1) write the training file without the hold-out designs,
# (2) print the resolved config and stop if it differs from easy-monkey-341's, (3) train once.

set -euo pipefail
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

PF="$REPO_ROOT/project_folder"
R="$PF/revisions/R1.2_v_fixed_config"
C="$R/classifier"
PY=/home/icb/alessandro.palma/miniconda3/envs/sc_exp_design_12/bin/python
export HYDRA_FULL_ERROR=1
echo "Job ID: $SLURM_JOB_ID  Node: $SLURMD_NODENAME  Repo: $REPO_ROOT"
date

# (1) data
if [ ! -f "$C/data/adata_train.h5ad" ]; then
    "$PY" -u "$REPO_ROOT/scripts/revisions/R1.2v_write_classifier_data.py" \
        --source "$PF/derived/loop1_annotated_500k.h5ad" \
        --holdout-json "$R/holdout_final/seed_0/run_info.json" \
        --out-dir "$C/data"
fi

# (2) configuration of easy-monkey-341, data and output paths changed
STAMP=$(date +%Y-%m-%d_%H-%M-%S)
mkdir -p "$C/checkpoints" "$C/logs/$STAMP"
OVERRIDES=(
    model=cell_type_bloodplus
    transforms=bloodplus
    model.target_covariates_latent_dim=32
    'model.target_covariates_encoder_mlp_kwargs.hidden_dims="256-256"'
    model.target_covariates_encoder_mlp_kwargs.use_batchnorm=true
    model.target_covariates_encoder_mlp_kwargs.use_dropout=true
    model.target_covariates_encoder_mlp_kwargs.dropout_rate=0.1
    model.optimizer_kwargs.lr=5e-05
    +model.optimizer_kwargs.weight_decay=5e-05
    training.use_class_weights=false
    training.train_batch_size=8192
    "paths.h5ad_path=$C/data/adata_train.h5ad"
    "paths.dump_dir=$C/checkpoints/$STAMP"
    "paths.log_dir=$C/logs/$STAMP"
    callbacks.wandb_project_name=R1.2v_classifier
    +optimized_metric=all_conditions_wasserstein_distance  # set by the original sweep config; unused in training
)
TRAIN="$REPO_ROOT/scripts/forward/train/train_target_prediction_model.py"
"$PY" "$TRAIN" "${OVERRIDES[@]}" --cfg job --resolve > "$C/logs/$STAMP/resolved_config.yaml"
"$PY" - "$C/logs/$STAMP/resolved_config.yaml" "$C/easy-monkey-341_wandb_config.json" <<'PYEOF'
import json, sys, yaml
new = yaml.safe_load(open(sys.argv[1])); ref = json.load(open(sys.argv[2]))
def flat(d, p=""):
    out = {}
    for k, v in d.items():
        out.update(flat(v, f"{p}{k}.") if isinstance(v, dict) else {f"{p}{k}": v})
    return out
fn, fr = flat(new), flat(ref)
def norm(v):
    try:
        return float(v) if not isinstance(v, bool) else v
    except (TypeError, ValueError):
        return str(v)
ignore = ("paths.", "callbacks.wandb_project_name")
diff = {k: (fr[k], fn.get(k)) for k in sorted(fr)
        if not k.startswith(ignore) and norm(fr[k]) != norm(fn.get(k))}
extra = sorted(k for k in fn if k not in fr)
print("keys only in the new config (not compared):", extra)
print("config differences vs easy-monkey-341 (reference, new):", json.dumps(diff, indent=1, default=str))
if diff:
    sys.exit("resolved config differs from easy-monkey-341; not training")
PYEOF

# (3) train
"$PY" -u "$TRAIN" "${OVERRIDES[@]}"
ls -la "$C/checkpoints/$STAMP"
date
