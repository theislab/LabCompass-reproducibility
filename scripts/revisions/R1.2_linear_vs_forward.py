"""Referee question: is the forward model worth it, next to a linear map from the recipe?

Two ways to predict the cell-type composition of a design from its protocol values:

  linear    protocol -> multinomial logistic regression -> composition
  pipeline  protocol -> forward model -> generated cells -> classifier -> composition  (what the study does)

Reference point: Loop 1 of the paper. The six held-out designs 205-210 are predicted by a model trained on
the screen alone, with the paper's Loop 1 checkpoints (paths=loop0: likely-donkey-20 FlowMatching,
dandy-vortex-20 classifier, head "cell_type"; the pair released as loop0 in release/checkpoints/manifest.json), 20,000 cells per condition, 1,000 Euler steps, conditions =
log1p of the unique protocol vectors, as in R1.2_reproduce_loop2_heldout.py.

Both arms are trained on the same cells and scored against the same labels:
  - training cells: loop1/adata_500k.h5ad minus designs 205-210, i.e. the 116 screen designs;
  - labels: the Loop 1 classifier applied to measured cells, for the linear model's training targets,
    for the measured composition of the held-out designs, and for the generated cells;
  - the designs the checkpoint itself was trained on are read back from it and reported, so any overlap
    with 205-210 would be visible (none is expected).

Four linear variants are fitted: features log1p(protocol) or the raw protocol values, cells weighted so
that every design counts equally or not. log1p + per-design weights is the primary one: the same input
transform the forward model gets, and the same per-design objective as the metric.

205-210 were retrieved in silico rather than generated for a cell-type target, so there is no
target-fraction read-out here; the comparison is on composition distances only.

Writes only to --out-dir: per_design.csv, summary.csv, composition_long.csv, run_info.json.
"""
import argparse
import importlib.util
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
from experiment_utils import generate_with_condition, get_forward_model  # noqa: E402

_spec = importlib.util.spec_from_file_location("ev", REPO / "scripts/revisions/R1.2v_evaluate_holdout.py")
ev = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(ev)
comp_metrics = ev.comp_metrics

log = logging.getLogger("R1.2-linear")
DATA = "project_folder/output/loops/data/loop1/adata_500k.h5ad"
COLUMN = "cell_type"
VARIANTS = [("log1p", True), ("log1p", False), ("raw", True), ("raw", False)]
METRICS = ["aitchison", "jensen_shannon", "total_variation", "hellinger", "symmetric_kl"]


def compose():
    with hydra.initialize_config_dir(config_dir=str(REPO / "inverse/loss_guidance/config"), version_base=None):
        return hydra.compose(config_name="run_inverse", overrides=["annotation=bloodplus", "paths=loop0"])


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--seeds", default="0,1,2")
    ap.add_argument("--num-samples", type=int, default=20_000)
    ap.add_argument("--num-time-steps", type=int, default=1000)
    ap.add_argument("--data", default=DATA)
    ap.add_argument("--test-designs", default="205,206,207,208,209,210")
    ap.add_argument("--max-iter", type=int, default=2000)
    a = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    out = Path(a.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    seeds = [int(s) for s in a.seeds.split(",")]
    test_designs = [int(x) for x in a.test_designs.split(",")]

    cfg = compose()
    for k in ("perturbation_prediction_path", "ct_classifier_path"):
        if not Path(cfg.paths[k]).exists():
            raise FileNotFoundError(cfg.paths[k])
    scatter_cols = list(cfg.annotation.scatter_columns)
    protocol_cols = list(cfg.annotation.protocol_columns)
    log.info(f"protocol columns ({len(protocol_cols)}): {protocol_cols}")

    adata = sc.read_h5ad(REPO / a.data)
    missing = [c for c in protocol_cols + scatter_cols + ["experiment_number"] if c not in adata.obs]
    if missing:
        raise SystemExit(f"{a.data}: missing columns {missing}")
    design = adata.obs["experiment_number"].astype(int).values
    if not set(test_designs) <= set(design):
        raise SystemExit(f"held-out designs missing from the data: {sorted(set(test_designs) - set(design))}")
    X_all = np.asarray(adata.X)
    S_all = adata.obs[scatter_cols].astype(float).values
    P_all = adata.obs[protocol_cols].astype(float).values
    is_test = np.isin(design, test_designs)
    log.info(f"{adata.n_obs} cells; training designs {len(set(design[~is_test]))}, "
             f"held out {sorted(set(design[is_test]))}")

    # one condition per held-out design
    X_cond, exp_of = [], {}
    for d in test_designs:
        u = np.unique(P_all[design == d], axis=0)
        if len(u) != 1:
            raise SystemExit(f"design {d} has {len(u)} distinct protocol vectors")
        exp_of[len(X_cond)] = d
        X_cond.append(u[0])
    X_cond = np.asarray(X_cond)

    # ---- model and classifier
    fwd, (fm, clf) = get_forward_model(cfg, logger=log)
    fm.velocity_field.eval()
    clf.target_prediction_model.eval()
    fm_designs = sorted(set(fm.train_data.adata.obs["experiment_number"].astype(int).values.tolist()))
    overlap = sorted(set(fm_designs) & set(test_designs))
    log.info(f"checkpoint was trained on {len(fm_designs)} designs; overlap with the held-out set: {overlap}")
    if overlap:
        log.warning(f"THE FORWARD MODEL SAW HELD-OUT DESIGNS {overlap} DURING TRAINING; "
                    f"their rows are marked model_saw_design=True and should be read separately")
    tad = clf.train_data.adata
    classes = np.array(LabelEncoder().fit(tad.obs[COLUMN].values).classes_.tolist())
    ch_c, sc_c = tad.uns["X_channel_params"], tad.uns["X_scatter_params"]
    dev = getattr(clf, "device", "cpu")
    cidx = pd.Index(adata.var_names.astype(str)).get_indexer(tad.var_names.astype(str))
    if (cidx < 0).any():
        raise SystemExit(f"markers missing from the data: {tad.var_names[cidx < 0].tolist()}")
    log.info(f"{len(classes)} classes: {classes.tolist()}")

    def clf_fn(x_raw, s_raw):
        xx = np.concatenate([(x_raw[:, cidx] - ch_c["mean"]) / ch_c["std"],
                             (s_raw - sc_c["mean"]) / sc_c["std"]], 1)
        return np.concatenate([clf.predict(torch.from_numpy(xx[i:i + 8192].astype(np.float32)).to(dev))
                               [COLUMN].argmax(1).cpu().numpy() for i in range(0, len(xx), 8192)])

    def counts_of(labels):
        return np.bincount(labels, minlength=len(classes)).astype(float)

    labels_all = clf_fn(X_all, S_all)
    real_counts = {d: counts_of(labels_all[design == d]) for d in test_designs}
    for d in test_designs:
        log.info(f"design {d}: {int((design == d).sum())} measured cells")

    # ---- arm 1: the pipeline
    rows, comp_rows = [], []
    model_counts = {}
    for s in seeds:
        torch.manual_seed(s)
        np.random.seed(s)
        pred = generate_with_condition(np.log1p(X_cond), fwd, a.num_time_steps,
                                       {"method": "euler", "atol": 5e-5, "rtol": 5e-5}, None,
                                       num_samples=a.num_samples, logger=log, cell_type_column=COLUMN)
        lab = np.asarray(pred["ct_probs"]).argmax(-1)      # [cells, conditions]
        for i, d in exp_of.items():
            model_counts[(d, s)] = counts_of(lab[:, i])
        log.info(f"  pipeline seed {s} done")
    del fwd, fm
    torch.cuda.empty_cache()

    for (d, s), c in model_counts.items():
        rows.append({"design": d, "arm": "forward model + classifier", "features": "-", "weights": "-",
                     "seed": s, "model_saw_design": d in overlap,
                     **comp_metrics(c, real_counts[d])})

    # ---- arm 2: the linear classifier, on the same training cells
    y_train = labels_all[~is_test]
    P_train = P_all[~is_test]
    d_train = design[~is_test]
    n_per_design = pd.Series(d_train).value_counts()
    w_design = 1.0 / n_per_design.reindex(d_train).values
    w_design = w_design / w_design.mean()
    lin_counts = {}
    for feat, weighted in VARIANTS:
        wname = "per-design weights" if weighted else "per-cell"
        name = f"linear ({feat}, {wname})"
        Ztr = np.log1p(P_train) if feat == "log1p" else P_train
        Zte = np.log1p(X_cond) if feat == "log1p" else X_cond
        sclr = StandardScaler().fit(Ztr)
        lr = LogisticRegression(max_iter=a.max_iter, n_jobs=-1)
        lr.fit(sclr.transform(Ztr), y_train, sample_weight=w_design if weighted else None)
        prob = lr.predict_proba(sclr.transform(Zte))       # [conditions, classes seen in training]
        full = np.zeros((len(X_cond), len(classes)))
        full[:, lr.classes_] = prob
        for i, d in exp_of.items():
            c = full[i] * a.num_samples                    # same scale as the generated counts
            lin_counts[(d, name)] = c
            rows.append({"design": d, "arm": name, "features": feat, "weights": wname, "seed": -1,
                         "model_saw_design": d in overlap, **comp_metrics(c, real_counts[d])})
        log.info(f"  {name}: fitted, training accuracy {lr.score(sclr.transform(Ztr), y_train):.3f}")

    # ---- composition table
    for d in test_designs:
        tot = real_counts[d].sum()
        for k, c in list(model_counts.items()) + list(lin_counts.items()):
            if k[0] != d:
                continue
            arm = "forward model + classifier" if isinstance(k[1], (int, np.integer)) else k[1]
            seed = int(k[1]) if isinstance(k[1], (int, np.integer)) else -1
            for j, ct in enumerate(classes):
                comp_rows.append({"design": d, "arm": arm, "seed": seed, "cell_type": ct,
                                  "frac_pred": c[j] / c.sum(), "frac_real": real_counts[d][j] / tot})

    per = pd.DataFrame(rows)
    per.to_csv(out / "per_design.csv", index=False)
    pd.DataFrame(comp_rows).to_csv(out / "composition_long.csv", index=False)

    pm = per.groupby(["design", "arm"])[METRICS].mean().reset_index()   # average over generation seeds
    summ = pm.groupby("arm")[METRICS].agg(["mean", "median"])
    summ.columns = [f"{m}_{s}" for m, s in summ.columns]
    summ = summ.reset_index()
    summ.to_csv(out / "summary.csv", index=False)
    json.dump({"args": vars(a), "designs": exp_of, "classes": classes.tolist(),
               "fm": str(cfg.paths.perturbation_prediction_path), "clf": str(cfg.paths.ct_classifier_path),
               "column": COLUMN, "n_training_cells": int((~is_test).sum()),
               "n_training_designs": int(len(set(d_train))),
               "checkpoint_training_designs": fm_designs,
               "checkpoint_overlap_with_heldout": overlap},
              open(out / "run_info.json", "w"), indent=2, default=str)
    with pd.option_context("display.width", 250):
        print("\nper design (generation seeds averaged)\n",
              pm.pivot(index="design", columns="arm", values="aitchison").round(3).to_string())
        print("\nover the six designs\n", summ.round(4).to_string(index=False))
    log.info(f"done -> {out}")


if __name__ == "__main__":
    main()
