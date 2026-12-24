import sys
import os
import uuid
import json
import logging
from datetime import datetime
from pathlib import Path

import hydra
from omegaconf import DictConfig
import anndata as ad
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.preprocessing import LabelEncoder
import torch
from tqdm import tqdm

import labcompass

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
DTYPE = torch.float32

logging.basicConfig(
    level=logging.INFO,
    format="[%(asctime)s] - %(name)s: %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
    handlers=[logging.StreamHandler(sys.stdout)],
)
logger = logging.getLogger(__name__)


def _to_numpy(x):
    if hasattr(x, "detach"):
        x = x.detach().cpu().numpy()
    return np.asarray(x)


def retrieve_target_condition(target, config, logger):
    for key in ("condition", "x", "reference_condition", "target_condition"):
        if key in target:
            return _to_numpy(target[key]).ravel()
    if "target_condition" in config:
        return np.asarray(config.target_condition, dtype=float).ravel()
    logger.warning("No target condition available; skipping distance eval.")
    return None


def distance_to_target_log1p_space(candidates_raw, target):
    cand_log1p = np.log1p(np.clip(candidates_raw, 0, None))
    if target.min() >= 0 and target.max() < 20:
        target_log1p = target
    else:
        target_log1p = np.log1p(np.clip(target, 0, None))
    return np.linalg.norm(cand_log1p - target_log1p[None, :], axis=1)


@hydra.main(
    version_base=None,
    config_path="/lustre/groups/ml01/workspace/lorenzo.consoli/projects/SFC_cambridge/collab-goettgens-SFC/inverse/loss_guidance/config",
    config_name="run_inverse",
)
def main(config: DictConfig):
    sys.path.insert(0, "/lustre/groups/ml01/workspace/lorenzo.consoli/projects/SFC_cambridge/collab-goettgens-SFC/shared_utils")
    from experiment_utils import (
        get_observed_proportions_aligned,
        get_forward_model,
        generate_with_condition,
        get_distance_matrix,
        get_target_dict,
        get_loss_fn,
    )
    from inverse_utils import loss_fn_factory, sample_posterior_repeated
    from lambda_schedulers import schedulers_dict
    from train_utils import resolve_omegaconf_to_dictionary

    n_repeats = int(config.get("n_repeats", 5))
    scheduler_id = str(config.get("scheduler_id", "reciprocal"))

    run_id = f"{datetime.now().strftime('%Y-%m-%d_%H-%M-%S')}_{uuid.uuid4().hex[:8]}"
    logger.info(f"Starting inverse run {run_id}")

    out_dir = Path(config.paths.output_dir) / run_id
    out_dir.mkdir(parents=True, exist_ok=True)

    # ---- Load linear model ----
    model_file = Path(config.paths.lin_model_dir) / "model.pt"
    ckpt = torch.load(model_file, map_location=DEVICE, weights_only=False)
    state_dict = ckpt["state_dict"] if "state_dict" in ckpt else ckpt

    in_features  = state_dict["weight"].shape[1]
    out_features = state_dict["weight"].shape[0]

    lin_model = torch.nn.Linear(in_features, out_features).to(device=DEVICE, dtype=DTYPE)
    lin_model.load_state_dict(state_dict)
    lin_model.eval()
    for p in lin_model.parameters():
        p.requires_grad_(False)

    # ---- Forward models ----
    F_model, (phi_model, g_model) = get_forward_model(config)

    adata_train = g_model.train_data.adata
    ct_le = LabelEncoder().fit(adata_train.obs[config.ct_col].values)
    classes = ct_le.classes_.tolist()[:-1]

    # ---- Losses / targets ----
    loss_fns = get_loss_fn(config)
    target = get_target_dict(
        config, classes, config.loss.cell_type_column,
        F_model.forward_model.device,
    )
    non_linearity = torch.nn.Identity()
    compute_loss_generative, noise = loss_fn_factory(
        loss_fns, config, target, non_linearity, F_model
    )

    def compute_loss_linear(x1):
        return loss_fns["cell_type"](lin_model(x1), target["cell_type"])

    # ---- Prior + guided flow ----
    prior_cfm = labcompass.models.FlowMatchingWithScore.load(config.paths.prior_flow_path)
    prior_fm = labcompass.models.FlowMap.load(config.paths.prior_flow_map_path)
    guided_flow = labcompass.inverse.LossGuidedFlow(prior_cfm, prior_flow_map=prior_fm)

    # ---- Scheduler ----
    scheduler_cls = schedulers_dict.get(scheduler_id)
    if scheduler_cls is None:
        raise ValueError(f"Unknown scheduler_id: {scheduler_id}. "
                         f"Available: {list(schedulers_dict)}")
    lambda_scheduler_class = scheduler_cls(
        **resolve_omegaconf_to_dictionary(config.scheduler.scheduler_kwargs)
    )
    lambda_scheduler = lambda t: lambda_scheduler_class.compute_lambda_t(t)

    # ---- Inverse sampling: linear surrogate ----
    (trajectory_lin, loss_lin, lambda_lin, samples_lin, candidates_lin) = \
        sample_posterior_repeated(
            guided_flow, config, compute_loss_linear, lambda_scheduler,
            n_repeats=n_repeats,
        )

    # ---- Inverse sampling: generative surrogate ----
    (trajectory_gen, loss_gen, lambda_gen, samples_gen, candidates_gen) = \
        sample_posterior_repeated(
            guided_flow, config, compute_loss_generative, lambda_scheduler,
            n_repeats=n_repeats,
        )

    # ---- Prior baseline: unguided sampling + reranking via both surrogates ----
    logger.info("Generating prior baseline samples (unguided)...")
    try:
        prior_solver_kwargs = resolve_omegaconf_to_dictionary(config.forward_model.solver_kwargs)
    except Exception:
        logger.warning("config.forward_model.solver_kwargs not found; "
                       "using config.sampling.solver_kwargs")
        prior_solver_kwargs = resolve_omegaconf_to_dictionary(config.sampling.solver_kwargs)

    with torch.no_grad():
        prior_trajectory = prior_cfm.predict(
            {},
            batch_size=config.sampling.N*n_repeats,
            num_time_steps=config.sampling.num_time_steps,
            solver_kwargs=prior_solver_kwargs,
            return_trajectory=True,
        ).detach().cpu().numpy()

    samples_prior = np.maximum(np.expm1(prior_trajectory[-1]), 0)
    candidates_prior = pd.DataFrame(samples_prior, columns=list(candidates_lin.columns))
    logger.info(f"Prior baseline generated: {candidates_prior.shape}")

    # ---- Evaluate candidates under both surrogates ----
    num_time_steps = config.sampling.num_time_steps
    solver_kwargs = resolve_omegaconf_to_dictionary(config.sampling.solver_kwargs)

    eval_results = {}
    for cand_name, candidates in [
        ("lin",   candidates_lin),
        ("gen",   candidates_gen),
        ("prior", candidates_prior),
    ]:
        with torch.no_grad():
            Y_hat_lin = torch.nn.functional.softmax(
                lin_model(
                    torch.from_numpy(np.log1p(candidates.values)).to(
                        device=DEVICE, dtype=DTYPE
                    )
                ),
                dim=-1,
            ).cpu().numpy()
        phenotype_lin = pd.DataFrame(Y_hat_lin, columns=classes)

        Y_hat_gen = generate_with_condition(
            np.log1p(candidates.values),
            F_model,
            num_time_steps,
            solver_kwargs,
            ct_le,
            num_samples=None,
            noise=None,
            logger=None,
            cell_type_column="cell_type",
        )["ct_probs"]
        phenotype_gen = pd.DataFrame(Y_hat_gen, columns=classes)

        eval_results[cand_name] = {"lin": phenotype_lin, "gen": phenotype_gen}

    # ---- KDE plots for target cell type ----
    ct_col = config.loss.cell_type_column
    if ct_col not in classes:
        logger.warning(f"Target cell type '{ct_col}' not in classes; skipping KDE.")
    else:
        cand_names = list(eval_results.keys())  # lin, gen, prior

        # Fix surrogate, vary samples
        for sur_name in ("lin", "gen"):
            fig, ax = plt.subplots(figsize=(6, 4))
            for cand_name in cand_names:
                vals = eval_results[cand_name][sur_name][ct_col].values
                sns.kdeplot(vals, label=f"samples={cand_name}", ax=ax, fill=False)
            ax.set_title(f"Fix surrogate={sur_name}; vary samples")
            ax.set_xlabel(f"{ct_col} proportion")
            ax.legend()
            fig.tight_layout()
            fig.savefig(out_dir / f"kde_fixedsurrogate_{sur_name}.png", dpi=150)
            plt.close(fig)

        # Fix samples, vary surrogate
        for cand_name in cand_names:
            fig, ax = plt.subplots(figsize=(6, 4))
            for sur_name in ("lin", "gen"):
                vals = eval_results[cand_name][sur_name][ct_col].values
                sns.kdeplot(vals, label=f"surrogate={sur_name}", ax=ax, fill=False)
            ax.set_title(f"Fix samples={cand_name}; vary surrogate")
            ax.set_xlabel(f"{ct_col} proportion")
            ax.legend()
            fig.tight_layout()
            fig.savefig(out_dir / f"kde_fixedsamples_{cand_name}.png", dpi=150)
            plt.close(fig)

    # ---- Target condition + distance to x* ----
    target_condition = retrieve_target_condition(target, config, logger)
    distances = {}
    if target_condition is not None:
        for cand_name, candidates in [
            ("lin",   candidates_lin),
            ("gen",   candidates_gen),
            ("prior", candidates_prior),
        ]:
            distances[cand_name] = distance_to_target_log1p_space(
                candidates.values, target_condition
            )

        # KDE of distances
        fig, ax = plt.subplots(figsize=(6, 4))
        for cand_name, d in distances.items():
            sns.kdeplot(d, label=f"samples={cand_name}", ax=ax, fill=False)
        ax.set_title("L2 distance to target condition (log1p space)")
        ax.set_xlabel("||x* - x_target||")
        ax.legend()
        fig.tight_layout()
        fig.savefig(out_dir / "distances_kde.png", dpi=150)
        plt.close(fig)

        # Histogram of distances
        fig, ax = plt.subplots(figsize=(6, 4))
        for cand_name, d in distances.items():
            ax.hist(d, bins=30, alpha=0.5, label=f"samples={cand_name}")
        ax.set_title("L2 distance to target condition (histogram)")
        ax.set_xlabel("||x* - x_target||")
        ax.legend()
        fig.tight_layout()
        fig.savefig(out_dir / "distances_hist.png", dpi=150)
        plt.close(fig)

    # ---- Persist ----
    np.savez_compressed(out_dir / "trajectory_lin.npz", trajectory_lin)
    np.savez_compressed(out_dir / "trajectory_gen.npz", trajectory_gen)
    np.savez_compressed(out_dir / "trajectory_prior.npz", prior_trajectory)
    np.save(out_dir / "samples_lin.npy", samples_lin)
    np.save(out_dir / "samples_gen.npy", samples_gen)
    np.save(out_dir / "samples_prior.npy", samples_prior)
    candidates_lin.to_csv(out_dir / "candidates_lin.csv", index=False)
    candidates_gen.to_csv(out_dir / "candidates_gen.csv", index=False)
    candidates_prior.to_csv(out_dir / "candidates_prior.csv", index=False)
    np.save(out_dir / "loss_lin.npy", loss_lin)
    np.save(out_dir / "loss_gen.npy", loss_gen)
    np.save(out_dir / "lambda_lin.npy", lambda_lin)
    np.save(out_dir / "lambda_gen.npy", lambda_gen)

    for cand_name, d in eval_results.items():
        d["lin"].to_csv(out_dir / f"phenotype_{cand_name}_under_lin.csv", index=False)
        d["gen"].to_csv(out_dir / f"phenotype_{cand_name}_under_gen.csv", index=False)

    if target_condition is not None:
        np.save(out_dir / "target_condition.npy", target_condition)
        for cand_name, d in distances.items():
            np.save(out_dir / f"distances_to_target_{cand_name}.npy", d)
            pd.DataFrame({"distance": d}).to_csv(
                out_dir / f"distances_to_target_{cand_name}.csv", index=False
            )

    pd.DataFrame({k: _to_numpy(v).ravel() for k, v in target.items()}).to_csv(
        out_dir / "target.csv", index=False
    )

    (out_dir / "run.json").write_text(json.dumps({
        "run_id": run_id,
        "scheduler_id": scheduler_id,
        "n_repeats": n_repeats,
        "n_candidates_lin":   int(candidates_lin.shape[0]),
        "n_candidates_gen":   int(candidates_gen.shape[0]),
        "n_candidates_prior": int(candidates_prior.shape[0]),
        "target_cell_type": ct_col,
        "classes": list(classes),
        "has_target_condition": target_condition is not None,
        "mean_distance_to_target": {
            k: float(np.mean(v)) for k, v in distances.items()
        } if distances else None,
    }, indent=2))

    logger.info(f"Run {run_id} done. Artifacts: {out_dir}")


if __name__ == "__main__":
    main()
