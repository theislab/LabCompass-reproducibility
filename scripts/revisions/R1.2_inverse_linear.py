"""Referee question, inverse direction: what does the linear baseline propose when it is used to design?

The study's inverse step samples recipes from a flow-matching prior over the design space and steers that
sampling with the gradient of a loss that scores a candidate recipe by running the forward flow model
(recipe -> cells) and then the classifier (cells -> cell type). The linear baseline collapses that whole
forward stack into one map, recipe -> cell-type distribution, so it can be dropped into the same place.

Stage: Loop 1, the state from which the paper's Loop 2 designs (239-251) were proposed for the four targets
late_MgkPro, EryPro, HSCs and preProB. Released Loop 1 checkpoints (paths=loop1): classifier
easy-monkey-341, prior flow woven-dawn-22, prior flow map copper-thunder-24.

Two ways of using the linear model to design, both reported:
  guided  the released prior and guidance schedule, with the loss swapped for the linear model's
          cross-entropy on the target. Only the scorer changes, so the comparison isolates the forward model.
  box     no prior at all: maximise the linear model's target probability over the box spanned by the
          measured recipes. This is what someone holding only a linear model would do.

The forward flow model is never loaded here: neither arm needs it. What each proposal is actually worth is
scored separately (R1.2_inverse_score.py) with a later forward model, because the linear model's own
opinion of its proposal is exactly what is in question.

Reported per proposal: the recipe, the linear model's predicted target fraction (its own optimism), and the
distance to the nearest measured Loop 1 design in the log_max design space used for the out-of-distribution
plots (doses log1p divided by their max, O2 and days min-max; Euclidean).

Writes only to --out-dir: proposals.csv, linear_model.npz, measured_designs.csv, run_info.json.
"""
import argparse
import json
import logging
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import LabelEncoder, StandardScaler

REPO = Path(__file__).resolve().parents[2]
os.environ["REPO_ROOT"] = str(REPO)
sys.path.insert(0, str(REPO / "shared_utils"))
import hydra  # noqa: E402
import scanpy as sc  # noqa: E402
from labcompass.models import FlowMap, FlowMatchingWithScore, TargetPredictionModel  # noqa: E402
from labcompass.inverse import LossGuidedFlow  # noqa: E402
from lambda_schedulers import (ConstantLambdaScheduler, ExponentialDecayScheduler,  # noqa: E402
                               LinearDecayScheduler, ReciprocalDecayScheduler)

# the grid the released inverse sweep enumerates (config/hparam_search/sweep_*.yaml), 21 schedules x
# 3 step counts = 63 configurations per target. The sweep had no working selection metric
# (run_inverse_experiment.py returns 0.0 to Optuna), so nothing is selected here either: every
# configuration's proposals are kept and reported together.
SCHEDULES = ([("constant", l, None) for l in (1.0, 3.0, 5.0, 7.0, 10.0)]
             + [("reciprocal", l, None) for l in (1.0, 5.0, 7.0, 10.0)]
             + [("exp-decay", l, g) for l in (1.0, 5.0, 7.0) for g in (1.0, 2.0, 5.0)]
             + [("lin-decay", l, None) for l in (1.0, 5.0, 7.0)])
STEP_COUNTS = (100, 200, 500)
SCHED_CLS = {"constant": ConstantLambdaScheduler, "reciprocal": ReciprocalDecayScheduler,
             "exp-decay": ExponentialDecayScheduler, "lin-decay": LinearDecayScheduler}

log = logging.getLogger("R1.2-inverse")
DATA = "project_folder/output/loops/data/loop1/adata_500k.h5ad"
COLUMN = "cell_type"
TARGETS = ["late_MgkPro", "EryPro", "HSCs", "preProB"]
NON_DOSE = ["o2_[%]", "days_of_culture"]


def compose():
    with hydra.initialize_config_dir(config_dir=str(REPO / "inverse/loss_guidance/config"), version_base=None):
        return hydra.compose(config_name="run_inverse", overrides=["annotation=bloodplus", "paths=loop1"])


def log_max_space(P, cols, ref=None):
    """Doses: log1p / max log1p of the reference set. O2 and days: min-max of the reference set."""
    L = np.log1p(P)
    R = np.log1p(ref if ref is not None else P)
    out = np.zeros_like(L)
    for j, c in enumerate(cols):
        if c in NON_DOSE:
            lo, hi = R[:, j].min(), R[:, j].max()
            out[:, j] = (L[:, j] - lo) / (hi - lo if hi > lo else 1.0)
        else:
            m = R[:, j].max()
            out[:, j] = L[:, j] / (m if m > 0 else 1.0)
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--data", default=DATA)
    ap.add_argument("--targets", default=",".join(TARGETS))
    ap.add_argument("--n-samples", type=int, default=100, help="guided proposals per target (config: N=100)")
    ap.add_argument("--num-time-steps", type=int, default=500, help="guidance steps (config: 500)")
    ap.add_argument("--lmax", type=float, default=10.0, help="reciprocal scheduler lmax (config: 10)")
    ap.add_argument("--box-restarts", type=int, default=64)
    ap.add_argument("--box-steps", type=int, default=3000)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--max-iter", type=int, default=2000)
    a = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    out = Path(a.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(a.seed)
    np.random.seed(a.seed)

    cfg = compose()
    protocol_cols = list(cfg.annotation.protocol_columns)
    scatter_cols = list(cfg.annotation.scatter_columns)
    if set(protocol_cols) != set(cfg.annotation.log1p_exp_cols):
        raise SystemExit("this script assumes every protocol column is log1p-transformed")
    log.info(f"protocol columns ({len(protocol_cols)}): {protocol_cols}")

    # ---- measured Loop 1 data and the classifier
    adata = sc.read_h5ad(REPO / a.data)
    design = adata.obs["experiment_number"].astype(int).values
    P_all = adata.obs[protocol_cols].astype(float).values
    log.info(f"{adata.n_obs} cells, {len(set(design))} designs")

    clf = TargetPredictionModel.load(cfg.paths.ct_classifier_path)
    clf.target_prediction_model.eval()
    tad = clf.train_data.adata
    classes = np.array(LabelEncoder().fit(tad.obs[COLUMN].values).classes_.tolist())
    ch_c, sc_c = tad.uns["X_channel_params"], tad.uns["X_scatter_params"]
    dev = getattr(clf, "device", "cpu")
    cidx = pd.Index(adata.var_names.astype(str)).get_indexer(tad.var_names.astype(str))
    if (cidx < 0).any():
        raise SystemExit("markers missing from the data")
    xx = np.concatenate([(np.asarray(adata.X)[:, cidx] - ch_c["mean"]) / ch_c["std"],
                         (adata.obs[scatter_cols].astype(float).values - sc_c["mean"]) / sc_c["std"]], 1)
    y = np.concatenate([clf.predict(torch.from_numpy(xx[i:i + 8192].astype(np.float32)).to(dev))
                        [COLUMN].argmax(1).cpu().numpy() for i in range(0, len(xx), 8192)])
    log.info(f"classified {len(y)} measured cells into {len(classes)} types")

    # ---- the linear model: log1p(recipe) -> cell type
    Z = np.log1p(P_all)
    scaler = StandardScaler().fit(Z)
    lr = LogisticRegression(max_iter=a.max_iter)
    lr.fit(scaler.transform(Z), y)
    log.info(f"linear model fitted, training accuracy {lr.score(scaler.transform(Z), y):.3f}")
    W = np.zeros((len(classes), Z.shape[1]))
    b = np.full(len(classes), -1e4)                   # classes never seen get a negligible logit
    W[lr.classes_], b[lr.classes_] = lr.coef_, lr.intercept_
    np.savez(out / "linear_model.npz", W=W, b=b, mean=scaler.mean_, scale=scaler.scale_,
             classes=classes, protocol_cols=np.array(protocol_cols))

    t_dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    Wt = torch.tensor(W, dtype=torch.float32, device=t_dev)
    bt = torch.tensor(b, dtype=torch.float32, device=t_dev)
    mt = torch.tensor(scaler.mean_, dtype=torch.float32, device=t_dev)
    st = torch.tensor(scaler.scale_, dtype=torch.float32, device=t_dev)

    def logits_from_log1p(z):
        """z: recipes in log1p space, as the prior flow and the forward model both take them."""
        return ((z - mt) / st) @ Wt.T + bt

    # ---- unique measured recipes, for the distance read-out
    uniq, first = np.unique(P_all, axis=0, return_index=True)
    uniq_design = design[first]
    ref_lm = log_max_space(uniq, protocol_cols)
    pd.DataFrame(uniq, columns=protocol_cols).assign(design=uniq_design).to_csv(
        out / "measured_designs.csv", index=False)

    box = (np.log1p(uniq).min(0), np.log1p(uniq).max(0))   # the box spanned by the measured recipes

    def nn_distance(P):
        D = np.linalg.norm(log_max_space(P, protocol_cols, ref=uniq)[:, None, :] - ref_lm[None], axis=-1)
        j = D.argmin(1)
        return D.min(1), uniq_design[j]

    # ---- the prior over designs
    prior = FlowMatchingWithScore.load(cfg.paths.prior_flow_path)
    prior_map = FlowMap.load(cfg.paths.prior_flow_map_path) if cfg.paths.get("prior_flow_map_path") else None
    flow_dim = prior.cvf_config.flow_dim
    if flow_dim != len(protocol_cols):
        raise SystemExit(f"prior flow dim {flow_dim} != {len(protocol_cols)} protocol columns")
    guided = LossGuidedFlow(prior, prior_flow_map=prior_map)
    # labcompass' guided_vf_fn calls lambda_scheduler(t); the shared_utils schedulers expose
    # compute_lambda_t, so bind that. Same schedule as the released config: clamp((1-t)/t, 0, lmax).
    relu = torch.nn.ReLU()

    rows = []
    for target in a.targets.split(","):
        k = int(np.where(classes == target)[0][0])
        log.info(f"=== target {target} (class {k})")

        # 1. the released prior and schedule, with the linear model as the scorer
        def loss_fn(x1, k=k):
            return torch.nn.functional.cross_entropy(
                logits_from_log1p(relu(x1)), torch.full((len(x1),), k, device=x1.device), reduction="none")

        for sid, lmax, gamma in SCHEDULES:
            kw = {"lmax": lmax} if gamma is None else {"lmax": lmax, "gamma": gamma}
            sched = SCHED_CLS[sid](**kw).compute_lambda_t
            for steps in STEP_COUNTS:
                traj, loss_hist, _ = guided.sample_posterior(
                    a.n_samples, loss_fn, lambda_scheduler=sched,
                    num_time_steps=steps, solver_kwargs={"method": "euler"})
                z = np.maximum(traj[-1], 0.0)               # relu, as the released run applies it
                add(rows, "guided (prior + linear scorer)", target, np.expm1(z), protocol_cols,
                    logits_from_log1p, k, t_dev, nn_distance, box,
                    cfg={"scheduler": sid, "lmax": lmax, "gamma": gamma, "num_time_steps": steps,
                         "terminal_guidance_loss": float(loss_hist[-1].mean())})
            log.info(f"  {sid} lmax={lmax} gamma={gamma}: done")

        # 2. no prior: maximise the target probability inside the box of the measured recipes
        lo = torch.tensor(box[0], dtype=torch.float32, device=t_dev)
        hi = torch.tensor(box[1], dtype=torch.float32, device=t_dev)
        g = torch.Generator(device="cpu").manual_seed(a.seed)
        z0 = lo + (hi - lo) * torch.rand(a.box_restarts, flow_dim, generator=g).to(t_dev)
        zv = z0.clone().requires_grad_(True)
        opt = torch.optim.Adam([zv], lr=0.02)
        for _ in range(a.box_steps):
            loss = torch.nn.functional.cross_entropy(
                logits_from_log1p(zv), torch.full((len(zv),), k, device=t_dev))
            opt.zero_grad()
            loss.backward()
            opt.step()
            with torch.no_grad():
                zv.clamp_(lo, hi)
        P = np.expm1(zv.detach().cpu().numpy())
        add(rows, "box (linear scorer, no prior)", target, P, protocol_cols, logits_from_log1p, k, t_dev,
            nn_distance, box, cfg={"scheduler": "-", "lmax": np.nan, "gamma": np.nan,
                                   "num_time_steps": a.box_steps, "terminal_guidance_loss": np.nan})

    df = pd.DataFrame(rows)
    df.to_csv(out / "proposals.csv", index=False)
    json.dump({"args": vars(a), "classes": classes.tolist(), "protocol_cols": protocol_cols,
               "clf": str(cfg.paths.ct_classifier_path), "prior": str(cfg.paths.prior_flow_path),
               "prior_map": str(cfg.paths.prior_flow_map_path),
               "n_measured_designs": int(len(uniq)), "n_cells": int(adata.n_obs)},
              open(out / "run_info.json", "w"), indent=2, default=str)
    with pd.option_context("display.width", 250):
        s = df.groupby(["arm", "target"]).agg(
            n=("sample", "size"),
            linear_target_fraction=("linear_target_fraction", "mean"),
            nn_distance=("nn_distance", "mean"), at_box_edge=("frac_params_at_edge", "mean")).round(3)
        print("\n", s.to_string())
    log.info(f"done -> {out}")


def add(rows, arm, target, P, cols, logits_fn, k, dev, nn_distance, box, cfg):
    z = torch.tensor(np.log1p(P), dtype=torch.float32, device=dev)
    with torch.no_grad():
        p = torch.softmax(logits_fn(z), -1).cpu().numpy()
    d, nearest = nn_distance(P)
    lo, hi = box
    for i in range(len(P)):
        r = {"arm": arm, "target": target, "sample": i, "linear_target_fraction": float(p[i, k]),
             "nn_distance": float(d[i]), "nearest_design": int(nearest[i]),
             "frac_params_at_edge": float(np.mean((np.abs(np.log1p(P[i]) - lo) < 1e-6)
                                                  | (np.abs(np.log1p(P[i]) - hi) < 1e-6)))}
        r.update(cfg)
        r.update({c: float(P[i, j]) for j, c in enumerate(cols)})
        rows.append(r)


if __name__ == "__main__":
    main()
