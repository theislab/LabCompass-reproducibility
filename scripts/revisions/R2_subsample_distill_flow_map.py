"""
Train one protocol-prior flow per design subset of the R2 subsampling / loop-replay experiment.

The inverse pipeline estimates x1 from xt with the distilled flow map when one is given, and with a
single Euler step of the prior velocity field when it is not. Those are different estimators, and every
published run supplied a flow map, so the replay needs one per prior to use the same code path the
paper's designs came from. (The no-flow-map branch in shared_utils/loss_guidance.py also references an
attribute `prior_vf` that is never assigned, so it raises before it reaches the sampler.)

Why this exists instead of `scripts/prior/train/distill_flow_map_prior.py`:

  * The published script takes the teacher's training matrix out of the forward model checkpoint
    (`model.train_data.perturbation_data`). Our forward runs were written with
    `callbacks.slim_checkpoint=true`, which sets exactly that field to `None`, so the published
    script cannot read them.

  * The prior must encode *only* the designs its paired forward model saw. Reusing the released
    Loop-4 prior would feed every small-screen run a protocol distribution shaped by all 163
    designs, which is precisely the leak the experiment is meant to rule out.

So the matrix is rebuilt from the data pipeline rather than from the checkpoint: the same
`get_adata_splits` call the forward run made, with the same `data.keep_designs_json` manifest,
and the per-cell `obsm[protocol_obsm_key]` it produces. That matters in two ways that a
reconstruction from `designs_parameters.csv` would get wrong:

  * the rows are per cell, not per design, so designs stay weighted by their cell count
    (`labcompass.data.container` asserts the perturbation matrix matches the cell count);
  * the columns have been through the per-column transforms (log1p etc.) that
    `annotate_perturbations` applies, not raw concentrations.

One flow map per prior: 20 manifests, 20 priors, 20 flow maps.

Usage:
    python R2_subsample_distill_flow_map.py --tag N20_d0 --step step0_screen [--seed 42]
"""
import argparse
import json
import logging
import os
import subprocess
import sys
import traceback
from pathlib import Path

import anndata as ad
import numpy as np
import pandas as pd
import torch

REPO_ROOT = Path(__file__).resolve().parents[2]
os.environ.setdefault("REPO_ROOT", str(REPO_ROOT))
sys.path.insert(0, str(REPO_ROOT / "shared_utils"))

import hydra  # noqa: E402
from omegaconf import OmegaConf  # noqa: E402

from labcompass.config import NeuralFlowMapConfig  # noqa: E402
from labcompass.models import FlowMap, FlowMatchingWithScore  # noqa: E402
from labcompass.utils import set_reproducibility  # noqa: E402
from labcompass.training.callbacks import WandBLogger, MetricsCallBack, TrainingCallBacks  # noqa: E402

logging.basicConfig(level=logging.INFO, format="[%(asctime)s][%(name)s][%(levelname)s] - %(message)s")
logger = logging.getLogger("R2-subsample-flowmap")

SUB_ROOT = REPO_ROOT / "project_folder/revisions/R2_subsampling"
MANIFESTS = SUB_ROOT / "manifests"

# the stage file each step trains on, identical to R2_subsample_train.sbatch
STAGE_SOURCE = {
    "step0_screen": "data_armC/D1/adata_train.h5ad",
    "step1_D1":     "data_armC/D1/adata_train.h5ad",
    "step2_D2p5":   "data_armC/D2.5/adata_train.h5ad",   # superseded, kept for the old runs
    "step2_D3":     "data_final/D3/adata_train.h5ad",
    "step3_D3":     "data_final/D3/adata_train.h5ad",
}
R12V = REPO_ROOT / "project_folder/revisions/R1.2_v_fixed_config"

# the forward runs' data overrides, copied from R2_subsample_train.sbatch so the prior sees
# the same columns, the same transforms and the same split as the model it will be paired with
FORWARD_OVERRIDES = [
    "annotation=bloodplus_loop3",
    "transforms=bloodplus",
    "paths=r2sub",
    "data=protocol_concat",
    "vf=default_protocol_concat_loop3",
    'data.sample_rep=X_channel_standardized+X_scatter_standardized',
    "split.mode=in-distribution",
    'split.obs_column="protocol_id"',
    "split.unique_value_ids=0",
]
EXPECTED_N_PROTOCOL_COLUMNS = 15  # bloodplus_loop3, i.e. including ly_cocktail_[ul/well]


def git_commit() -> str:
    try:
        return subprocess.check_output(["git", "-C", str(REPO_ROOT), "rev-parse", "HEAD"],
                                       text=True).strip()
    except Exception:
        return "unknown"


def compose(config_dir: Path, config_name: str, overrides: list[str]):
    """Compose one hydra config from an absolute directory, leaving the global state clean."""
    with hydra.initialize_config_dir(version_base=None, config_dir=str(config_dir)):
        return hydra.compose(config_name=config_name, overrides=overrides)


def build_condition_adata(adata, protocol_columns, obsm_key, what: str):
    """The per-cell protocol matrix the forward model was conditioned on, as an AnnData."""
    if obsm_key not in adata.obsm:
        raise KeyError(f"{what}: obsm['{obsm_key}'] missing; got {list(adata.obsm)}")
    X = np.asarray(adata.obsm[obsm_key])
    if X.shape[0] != adata.n_obs:
        raise ValueError(f"{what}: protocol matrix has {X.shape[0]} rows for {adata.n_obs} cells")
    if X.shape[1] != len(protocol_columns):
        raise ValueError(f"{what}: protocol matrix is {X.shape[1]} columns wide but the annotation "
                         f"names {len(protocol_columns)}: {list(protocol_columns)}")
    logger.info(f"{what}: condition matrix {X.shape}")
    return ad.AnnData(X=X, var=pd.DataFrame(index=list(protocol_columns)))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", required=True, help="e.g. N20_d0, N40_d1, N116_d0")
    ap.add_argument("--step", required=True, choices=sorted(STAGE_SOURCE))
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--dump-dir", default=None)
    ap.add_argument("--log-dir", default=None)
    a = ap.parse_args()

    manifest = MANIFESTS / f"{a.tag}_{a.step}.json"
    if not manifest.exists():
        raise FileNotFoundError(f"manifest missing: {manifest}")
    source = R12V / STAGE_SOURCE[a.step]
    if not source.exists():
        raise FileNotFoundError(f"stage file missing: {source}")

    designs = sorted(int(d) for d in json.loads(manifest.read_text())["designs"])
    dump_dir = Path(a.dump_dir or SUB_ROOT / "flow_maps" / a.tag / a.step)
    log_dir = Path(a.log_dir or SUB_ROOT / "logs_flowmap" / a.tag / a.step)
    dump_dir.mkdir(parents=True, exist_ok=True)
    log_dir.mkdir(parents=True, exist_ok=True)

    logger.info(f"tag={a.tag} step={a.step} seed={a.seed}")
    logger.info(f"manifest={manifest} ({len(designs)} designs)")
    logger.info(f"source={source}")
    logger.info(f"dump_dir={dump_dir}")

    # ---------------------------------------------------------------- data
    # the forward run's own config, so the prior sees an identically prepared matrix
    # paths=r2sub resolves these three from the environment, as the forward launcher does.
    # The split is deliberately NOT reseeded: the forward runs left split.random_state at its
    # default (42) and varied only reproducibility.seed, so every run of a given design set
    # shares one train/validation split. The prior has to sit on that same split.
    os.environ["R2SUB_TAG"] = a.tag
    os.environ["R2SUB_STEP"] = a.step
    os.environ["R2SUB_SOURCE"] = str(source)
    fwd_cfg = compose(
        REPO_ROOT / "forward/conditional_model/flow_matching/config",
        "train_cfm",
        FORWARD_OVERRIDES + [f"+data.keep_designs_json={manifest}"],
    )
    protocol_columns = list(fwd_cfg.annotation.protocol_columns)
    obsm_key = fwd_cfg.annotation.protocol_obsm_key
    if len(protocol_columns) != EXPECTED_N_PROTOCOL_COLUMNS:
        raise ValueError(f"expected {EXPECTED_N_PROTOCOL_COLUMNS} protocol columns for the forward "
                         f"models this prior pairs with, got {len(protocol_columns)}: {protocol_columns}")

    from data_utils import get_adata_splits  # noqa: E402  (needs REPO_ROOT on sys.path)

    logger.info("Building the design-filtered splits...")
    train_adata, ood_adatas_dict = get_adata_splits(fwd_cfg, logger_orig=logger)
    logger.info(f"Train split: {train_adata.n_obs} cells; "
                f"validation splits: { {k: v.n_obs for k, v in ood_adatas_dict.items()} }")

    seen = sorted(set(train_adata.obs["experiment_number"].astype(int)))
    if seen != designs:
        raise ValueError(f"train split holds designs {seen}, manifest names {designs}")
    logger.info(f"Design filter verified: {len(seen)} designs")

    train_condition = build_condition_adata(train_adata, protocol_columns, obsm_key, "train")
    val_conditions = {k: build_condition_adata(v, protocol_columns, obsm_key, f"val[{k}]")
                      for k, v in ood_adatas_dict.items()}
    n_cells = train_condition.n_obs
    del train_adata, ood_adatas_dict

    # ---------------------------------------------------------------- model
    prior_cfg = compose(REPO_ROOT / "prior/config", "distill_flow_map",
                        [f"paths.dump_dir={dump_dir}", f"paths.log_dir={log_dir}"])
    OmegaConf.set_struct(prior_cfg, False)
    prior_cfg.run.random_seed = a.seed

    logger.info(f"Reproducibility set to {a.seed}")
    set_reproducibility(a.seed)

    teacher_glob = sorted((SUB_ROOT / "priors" / a.tag / a.step).glob("*_FlowMatchingWithScore.pkl"))
    if len(teacher_glob) != 1:
        raise SystemExit(f"expected one prior for {a.tag}/{a.step}, found {teacher_glob}")
    logger.info(f"Loading teacher prior {teacher_glob[0]}")
    teacher_model = FlowMatchingWithScore.load(str(teacher_glob[0]))
    model_cls = FlowMap
    logger.info(f"Initializing model class {model_cls}...")

    from train_utils import parse_mlp_config_dictionary, resolve_omegaconf_to_dictionary  # noqa: E402

    flow_matching = model_cls(
        flow_type=prior_cfg.flow_matching.flow_type,
        flow_kwargs=resolve_omegaconf_to_dictionary(prior_cfg.flow_matching.flow_kwargs),
        coupling_type=prior_cfg.flow_matching.coupling_type,
        coupling_kwargs=resolve_omegaconf_to_dictionary(prior_cfg.flow_matching.coupling_kwargs),
        # FlowMap installs its own two-time (s, t) sampler when this is None; torch.rand would
        # hand the trainer a single tensor. distill_flow_map_prior.py passes None for the same reason.
        time_sampler=None,
        device_id=prior_cfg.flow_matching.device_id,
        generate_from_noise=prior_cfg.flow_matching.generate_from_noise,
        noise_distribution=torch.randn,
    )

    flow_matching.prepare_train_data(train_condition)
    for k, v in val_conditions.items():
        flow_matching.prepare_validation_data(k, v)
    logger.info("Data ready!")

    cvf_config = NeuralFlowMapConfig(
        flow_matching.train_data.state_data.shape[-1],
        encode_state=prior_cfg.vf.encode_state,
        state_encoder_output_dim=prior_cfg.vf.state_encoder_output_dim,
        state_encoder_mlp_kwargs=parse_mlp_config_dictionary({}, prior_cfg.vf.state_encoder_mlp_kwargs),
        encode_time=prior_cfg.vf.encode_time,
        use_sinusoidal_time_features=prior_cfg.vf.use_sinusoidal_time_features,
        time_features_num_freqs=prior_cfg.vf.time_features_num_freqs,
        time_features_max_periods=prior_cfg.vf.time_features_max_periods,
        time_encoder_output_dim=prior_cfg.vf.time_encoder_output_dim,
        time_encoder_mlp_kwargs=parse_mlp_config_dictionary({}, prior_cfg.vf.time_encoder_mlp_kwargs),
        use_guidance=False,
        decoder_mlp_kwargs=parse_mlp_config_dictionary({}, prior_cfg.vf.decoder_mlp_kwargs),
        conditioning_type=prior_cfg.vf.conditioning_type,
        n_resnet_blocks=prior_cfg.vf.n_resnet_blocks,
        resnet_dropout_prob=prior_cfg.vf.resnet_dropout_prob,
        resnet_normalization=prior_cfg.vf.resnet_normalization,
    )
    flow_matching.prepare_model(
        cvf_config,
        optimizer_class=torch.optim.Adam,
        optimizer_kwargs=resolve_omegaconf_to_dictionary(prior_cfg.model.optimizer_kwargs),
        lr_scheduler_class=None,
        lr_scheduler_kwargs=resolve_omegaconf_to_dictionary(prior_cfg.model.lr_scheduler_kwargs),
        lr_scheduler_step=prior_cfg.model.lr_scheduler_step,
        num_time_steps=prior_cfg.model.num_time_steps,
        solver_kwargs=resolve_omegaconf_to_dictionary(prior_cfg.model.solver_kwargs),
    )
    logger.info(f"Flow map initialized!\n{flow_matching.flow_map}")

    # ---------------------------------------------------------------- train
    wandb_callback = WandBLogger(
        project_name=prior_cfg.callbacks.wandb_project_name,
        log_dir=str(log_dir),
        config=prior_cfg,
        **resolve_omegaconf_to_dictionary(prior_cfg.callbacks.wandb_kwargs),
    )
    metrics_callback = MetricsCallBack(prior_cfg.callbacks.metrics, state_transforms=None)
    callbacks = TrainingCallBacks([wandb_callback, metrics_callback])

    logger.info("Distilling the flow map...")
    flow_matching.train(
        num_training_steps=prior_cfg.training.num_training_steps,
        valid_freq=prior_cfg.training.valid_freq,
        train_batch_size=prior_cfg.training.train_batch_size,
        validation_batch_size=prior_cfg.training.validation_batch_size,
        state_transforms=None,
        callbacks=callbacks,
        grad_steps_log_interval=prior_cfg.training.grad_steps_log_interval,
        num_treatments_to_load=prior_cfg.training.num_treatments_to_load,
        num_samples_per_validation_step=prior_cfg.training.num_samples_per_validation_step,
        cfg_prob_unconditional=prior_cfg.training.cfg_prob_unconditional,
        validation_cfg_guidance_strength=prior_cfg.training.validation_cfg_guidance_strength,
        num_grad_accumulation_steps=prior_cfg.training.num_grad_accumulation_steps,
        close_wandb_connection=False,
        sample_groups=prior_cfg.training.sample_groups,
        velocity_field=teacher_model.velocity_field,
    )
    logger.info("Flow map distilled!")

    # ---------------------------------------------------------------- save
    flow_matching.save(str(dump_dir), model_prefix=wandb_callback.run_name)
    checkpoint = dump_dir / f"{wandb_callback.run_name}_{flow_matching.__class__.__name__}.pkl"
    summary = {
        "tag": a.tag,
        "step": a.step,
        "seed": a.seed,
        "run_name": wandb_callback.run_name,
        "teacher": str(teacher_glob[0]),
        "manifest": str(manifest),
        "designs": designs,
        "n_designs": len(designs),
        "n_cells": int(n_cells),
        "source": str(source),
        "protocol_columns": protocol_columns,
        "condition_dim": int(train_condition.n_vars),
        "checkpoint": str(checkpoint),
        "validation_history": metrics_callback.history if hasattr(metrics_callback, "history") else None,
        "git_commit": git_commit(),
    }
    (dump_dir / "flow_map_summary.json").write_text(json.dumps(summary, indent=2))
    logger.info(f"Saved {checkpoint}")
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except Exception as e:
        logger.error(f"An error occurred: {e}")
        traceback.print_exc(file=sys.stderr)
        sys.exit(1)
