"""Referee comment R1.2.iii: reproduce Supplementary Tables 13 and 14 for all four Loop 2
held-out designs, with the checkpoints and procedure of the notebook that produced the paper
numbers (Lorenzo's compare_loop1_loop2_on_loop2p5.ipynb, run of 7 Aug 2026).

Held-out designs and targets: 248 late_MgkPro, 249 EryPro, 250 HSCs (pHSC), 251 preProB.
The original run scored 250 against preProB; that variant is also reported, for comparison.

Procedure (as in the notebook):
  - Loop 1: paths=bloodplus (eager-feather-1 FlowMatching, fancy-frog-982 classifier, head "cell_type").
    Loop 2: paths=bloodplus_loop2 with perturbation_prediction_path overridden to fresh-bee-21
    (loop2/2026-06-17_17-19-47), classifier major-hill-132, head "cell_type_leiden".
  - Data: loop2p5/replicate/adata_500k_residual.h5ad; annotation=bloodplus protocol and scatter
    columns; conditions = log1p of the unique protocol vectors.
  - Generation: 20,000 cells per condition, 1,000 Euler steps; inverse-standardised with each
    model's own parameters.
  - Table 13: Pearson correlation between measured and generated per-marker mean and SD, over
    the 20 channel markers in raw space.
  - Table 14: variance across 100 populations of 200 generated cells of the target-class
    probability (get_shuffled_populations(n_pops=100, n_iters=10), mean over iterations), as
    in the notebook. The notebook indexes classes with the Loop 1 label encoder for both models;
    "notebook" columns keep that, "own_classes" columns use each classifier's own label order.
Generation is not seeded in the notebook; here it is repeated over several seeds.
Writes only to --out-dir.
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
from scipy import stats
from sklearn.preprocessing import LabelEncoder

REPO = Path(__file__).resolve().parents[2]
os.environ["REPO_ROOT"] = str(REPO)
sys.path.insert(0, str(REPO / "shared_utils"))
import hydra  # noqa: E402
import scanpy as sc  # noqa: E402
from experiment_utils import generate_with_condition, get_forward_model, get_shuffled_populations  # noqa: E402

log = logging.getLogger("R1.2")
TARGETS = {248: "late_MgkPro", 249: "EryPro", 250: "HSCs", 251: "preProB"}
TARGETS_ORIGINAL = {248: "late_MgkPro", 249: "EryPro", 250: "preProB", 251: "preProB"}
PUBLISHED_T13 = {248: (0.440, 0.933, 0.458, 0.814), 249: (0.434, 0.812, 0.264, 0.930)}
LORENZO_T14 = {248: (5.975e-4, 4.876e-4), 249: (5.275e-4, 1.829e-4), 250: (2.373e-5, 1.383e-6), 251: (1.717e-5, 2.524e-5)}
LOOP2_FM = "project_folder/output/checkpoints/forward_model/loop2/2026-06-17_17-19-47/fresh-bee-21_FlowMatching.pkl"


def compose(paths, override_fm=None):
    with hydra.initialize_config_dir(config_dir=str(REPO / "inverse/loss_guidance/config"), version_base=None):
        ov = ["annotation=bloodplus", f"paths={paths}"]
        if override_fm:
            ov.append(f"paths.perturbation_prediction_path={REPO / override_fm}")
        return hydra.compose(config_name="run_inverse", overrides=ov)


def classes_of(model, column):
    return np.array(LabelEncoder().fit(model.train_data.adata.obs[column].values).classes_.tolist())


def run_model(cfg, cond_log1p, column, seeds, num_samples, steps):
    log.info(f"loading {cfg.paths.perturbation_prediction_path}")
    fwd, (fm, clf) = get_forward_model(cfg, logger=log)
    fm.velocity_field.eval()
    clf.target_prediction_model.eval()
    params = fm.train_data.adata.uns
    ch, sc_p = params["X_channel_params"], params["X_scatter_params"]
    own = classes_of(clf, column)
    out = {}
    for s in seeds:
        torch.manual_seed(s)
        np.random.seed(s)
        pred = generate_with_condition(cond_log1p, fwd, steps, {"method": "euler", "atol": 5e-5, "rtol": 5e-5},
                                       None, num_samples=num_samples, logger=log, cell_type_column=column)
        xc = pred["X_channel"] * ch["std"] + ch["mean"]
        out[s] = {"X_channel": xc, "ct_probs": pred["ct_probs"]}
        log.info(f"  seed {s} done")
    info = {"fm": str(cfg.paths.perturbation_prediction_path), "clf": str(cfg.paths.ct_classifier_path),
            "classes": own.tolist()}
    del fwd, fm, clf
    torch.cuda.empty_cache()
    return out, info


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--seeds", default="0,1,2,3,4")
    ap.add_argument("--num-samples", type=int, default=20_000)
    ap.add_argument("--num-time-steps", type=int, default=1000)
    a = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    out = Path(a.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    seeds = [int(s) for s in a.seeds.split(",")]

    cfg1 = compose("bloodplus")
    cfg2 = compose("bloodplus_loop2", override_fm=LOOP2_FM)
    for c in (cfg1, cfg2):
        for k in ("perturbation_prediction_path", "ct_classifier_path"):
            if not Path(c.paths[k]).exists():
                raise FileNotFoundError(c.paths[k])
    scatter_cols = list(cfg1.annotation.scatter_columns)
    protocol_cols = list(cfg1.annotation.protocol_columns)

    adata = sc.read_h5ad(REPO / "project_folder/output/loops/data/loop2p5/replicate/adata_500k_residual.h5ad")
    X_channel = np.asarray(adata.X)
    cond_data = adata.obs[protocol_cols].astype(float).values
    X_cond = np.unique(cond_data, axis=0)
    exp_of = {}
    for i, c in enumerate(X_cond):
        m = np.all(cond_data == c, axis=1)
        exp_of[i] = int(adata.obs.loc[m, "experiment_number"].astype(int).unique().item())
    log.info(f"conditions -> designs: {exp_of}")
    if sorted(exp_of.values()) != [248, 249, 250, 251]:
        raise ValueError(f"unexpected held-out designs: {exp_of}")
    markers = adata.var_names.tolist()

    res1, info1 = run_model(cfg1, np.log1p(X_cond), "cell_type", seeds, a.num_samples, a.num_time_steps)
    res2, info2 = run_model(cfg2, np.log1p(X_cond), "cell_type_leiden", seeds, a.num_samples, a.num_time_steps)
    nb_classes = np.array(info1["classes"])  # notebook: Loop 1 label encoder for both models
    same_order = info1["classes"] == info2["classes"]
    log.info(f"Loop 1 and Loop 2 classifier class order identical: {same_order}")

    t13, t14 = [], []
    for s in seeds:
        for i, d in exp_of.items():
            m = np.all(cond_data == X_cond[i], axis=1)
            real = X_channel[m]
            rm, rs = real.mean(0), real.std(0)
            row = {"seed": s, "design": d}
            for L, res in (("Loop 1", res1), ("Loop 2", res2)):
                g = res[s]["X_channel"][:, i]
                row[f"Mean {L}"], row[f"p Mean {L}"] = stats.pearsonr(rm, g.mean(0))
                row[f"Std {L}"], row[f"p Std {L}"] = stats.pearsonr(rs, g.std(0))
            t13.append(row)
            for variant, tmap in (("target", TARGETS), ("original_target", TARGETS_ORIGINAL)):
                ct = tmap[d]
                r = {"seed": s, "design": d, "variant": variant, "cell_type": ct}
                for L, res, info in (("Loop 1", res1, info1), ("Loop 2", res2, info2)):
                    probs = res[s]["ct_probs"][:, i]
                    pops = get_shuffled_populations(probs, n_pops=100, n_iters=10).mean(-2).mean(0)
                    r[f"{L} Uncertainty (notebook)"] = float(pops.var(-2)[list(nb_classes).index(ct)])
                    r[f"{L} Mean Prob (notebook)"] = float(pops.mean(-2)[list(nb_classes).index(ct)])
                    own = info["classes"]
                    if ct in own:
                        r[f"{L} Uncertainty (own_classes)"] = float(pops.var(-2)[own.index(ct)])
                        r[f"{L} Mean Prob (own_classes)"] = float(pops.mean(-2)[own.index(ct)])
                t14.append(r)
    t13, t14 = pd.DataFrame(t13), pd.DataFrame(t14)
    t13.to_csv(out / "table13_per_seed.csv", index=False)
    t14.to_csv(out / "table14_per_seed.csv", index=False)

    cols13 = ["Mean Loop 1", "Mean Loop 2", "Std Loop 1", "Std Loop 2"]
    s13 = t13.groupby("design")[cols13].agg(["mean", "std", "min", "max"])
    s13.to_csv(out / "table13_summary_over_seeds.csv")
    ucols = [c for c in t14.columns if "Uncertainty" in c or "Mean Prob" in c]
    s14 = t14.groupby(["variant", "design", "cell_type"])[ucols].agg(["mean", "std"])
    s14.to_csv(out / "table14_summary_over_seeds.csv")
    tg = t14[t14["variant"] == "target"].copy()
    for k in ("notebook", "own_classes"):
        if f"Loop 2 Uncertainty ({k})" in tg:
            tg[f"reduction % ({k})"] = 100 * (1 - tg[f"Loop 2 Uncertainty ({k})"] / tg[f"Loop 1 Uncertainty ({k})"])
    tg.groupby("design")[[c for c in tg.columns if c.startswith("reduction")]].agg(["mean", "std", "min", "max"]).to_csv(
        out / "table14_reduction_over_seeds.csv")
    json.dump({"args": vars(a), "seeds": seeds, "designs": exp_of, "loop1": info1, "loop2": {**info2, "classes": None},
               "loop2_classes": info2["classes"], "class_order_identical": same_order,
               "published_table13": PUBLISHED_T13, "lorenzo_run_table14": LORENZO_T14},
              open(out / "run_info.json", "w"), indent=2, default=str)
    log.info(f"done -> {out}")


if __name__ == "__main__":
    main()
