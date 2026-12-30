"""R1.2.v: evaluate the frozen and re-selected forward models on the held-out designs.

For every model of the experiment (arm A at D1-D4, arm B at D2-D4) this generates cells for the nine
hold-out designs and compares them with the measured cells of those designs. The hold-out designs were
not used for training, validation or configuration selection in either arm, and the classifier used to
label cells was retrained without them.

Metrics per design and model (W2 is excluded; it was unreliable in the Loop 1 vs Loop 2 analysis):
  1. cell distributions in standardised marker space: energy distance (Euclidean), RBF MMD,
     classifier two-sample test (cross-validated AUC; 0.5 = indistinguishable);
  2. per-marker distributions: 1-Wasserstein, Kolmogorov-Smirnov statistic, Jensen-Shannon divergence;
  3. cell-type composition from the retrained classifier: Aitchison, total variation, Jensen-Shannon,
     KL both ways, symmetric KL, Hellinger. The hold-out designs are screen designs without a target
     cell type, so no target error is computed;
  4. marker statistics: mean absolute error, RMSE, Lin's concordance and Pearson of per-marker means and SDs.

Reference, with the same metrics and sample sizes: the measurement noise floor, from splitting the
measured cells of each design into halves by replicate well.

Optional nearest-neighbour baseline (--nn-table, --nn-source-h5ad): each test design is "predicted" by the
measured cells of its nearest training design at each stage (table from R1.2v_nn_table.py), scored with the
same metrics. A model that only memorised its training designs cannot beat this baseline; the comparison
model vs baseline is written per arm, stage and design (baseline_comparison_*.csv).

Comparisons written out:
  - stage trend per arm: does the error fall as training data is added;
  - arm A against arm B at each stage, paired by design;
  - both of the above split by the distance band of the design (near / medium / far).

Sampling units: design (n = 9, the unit of the comparisons) and generation seed (synthetic sampling of
the same model, nested within design; not a biological replicate). Reads models, data and the classifier
read-only; writes only to --out-dir.
"""

import argparse
import json
import logging
import os
import sys
from pathlib import Path

import anndata as ad
import h5py
import matplotlib
import numpy as np
import pandas as pd
import torch
from anndata.io import read_elem
from scipy import stats
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.preprocessing import LabelEncoder

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

REPO = Path(__file__).resolve().parents[2]
os.environ.setdefault("REPO_ROOT", str(REPO))
sys.path.insert(0, str(REPO / "shared_utils"))
import hydra  # noqa: E402
from experiment_utils import generate_with_condition, get_forward_model  # noqa: E402
from labcompass.metrics import compute_e_distance, compute_mmd  # noqa: E402

log = logging.getLogger("R1.2v-eval")
PROTOCOL_COLUMNS = ["gm-csf_[ng_ml]", "tpo_[ng_ml]", "sr1_[nm]", "um171_[nm]", "um729_[µm]",
                    "scf_[ng_ml]", "butyzamide_[nm]", "retinoic_acid_[µm]", "ldl_[ng_ml]",
                    "il3_[ng_ml]", "o2_[%]", "days_of_culture", "il7_[ng_ml]", "mcsf_[ng_ml]",
                    "ly_cocktail_[ul/well]"]
STAGES = ["D1", "D2", "D2p5", "D3", "D4"]
LOWER_IS_BETTER = {"energy_distance", "mmd", "marker_w1", "marker_ks", "marker_js", "aitchison",
                   "total_variation", "jensen_shannon", "kl_real_to_pred", "kl_pred_to_real",
                   "symmetric_kl", "hellinger", "mean_mae", "mean_rmse", "sd_mae", "sd_rmse"}


def lin_ccc(a, b):
    ma, mb = a.mean(), b.mean()
    return 2 * np.cov(a, b, bias=True)[0, 1] / (a.var() + b.var() + (ma - mb) ** 2)


def c2st(a, b, rng, n=3000, min_per_class=50):
    n = min(n, len(a), len(b))
    if n < min_per_class:          # too few cells on one side for cross-validated AUC
        return float("nan")
    xa, xb = a[rng.choice(len(a), n, replace=False)], b[rng.choice(len(b), n, replace=False)]
    X, y = np.concatenate([xa, xb]), np.r_[np.zeros(n), np.ones(n)]
    clf = HistGradientBoostingClassifier(max_iter=200, random_state=0)
    return float(cross_val_score(clf, X, y, cv=StratifiedKFold(5, shuffle=True, random_state=0),
                                 scoring="roc_auc").mean())


def dist_metrics(pred, real, rng, n_dist, var):
    n = min(n_dist, len(pred), len(real))
    p, r = pred[rng.choice(len(pred), n, replace=False)], real[rng.choice(len(real), n, replace=False)]
    out = {"energy_distance": float(compute_e_distance(p, r, metric="euclidean")),
           "mmd": float(compute_mmd(p, r)), "c2st_auc": c2st(pred, real, rng)}
    w1, ks, js = [], [], []
    for j in range(real.shape[1]):
        a, b = pred[:, j], real[:, j]
        w1.append(stats.wasserstein_distance(a, b))
        ks.append(stats.ks_2samp(a, b).statistic)
        lo, hi = np.percentile(np.r_[a, b], [0.5, 99.5])
        ha, _ = np.histogram(np.clip(a, lo, hi), bins=50, range=(lo, hi))
        hb, _ = np.histogram(np.clip(b, lo, hi), bins=50, range=(lo, hi))
        ha, hb = (ha + 0.5) / (ha + 0.5).sum(), (hb + 0.5) / (hb + 0.5).sum()
        m = 0.5 * (ha + hb)
        js.append(0.5 * (stats.entropy(ha, m) + stats.entropy(hb, m)))
    out.update({"marker_w1": float(np.mean(w1)), "marker_ks": float(np.mean(ks)), "marker_js": float(np.mean(js))})
    pm, rm, ps, rs = pred.mean(0), real.mean(0), pred.std(0), real.std(0)
    out.update({"mean_mae": float(np.abs(pm - rm).mean()), "mean_rmse": float(np.sqrt(((pm - rm) ** 2).mean())),
                "mean_ccc": float(lin_ccc(rm, pm)), "mean_pearson": float(stats.pearsonr(rm, pm)[0]),
                "sd_mae": float(np.abs(ps - rs).mean()), "sd_rmse": float(np.sqrt(((ps - rs) ** 2).mean())),
                "sd_ccc": float(lin_ccc(rs, ps)), "sd_pearson": float(stats.pearsonr(rs, ps)[0])})
    return out, {"w1": w1, "ks": ks, "js": js}


def comp_metrics(c_pred, c_real, eps=0.5):
    p, q = (c_pred + eps) / (c_pred + eps).sum(), (c_real + eps) / (c_real + eps).sum()
    lp, lq = np.log(p), np.log(q)
    m = 0.5 * (p + q)
    return {"aitchison": float(np.sqrt((((lp - lp.mean()) - (lq - lq.mean())) ** 2).sum())),
            "total_variation": float(0.5 * np.abs(p - q).sum()),
            "jensen_shannon": float(0.5 * (stats.entropy(p, m) + stats.entropy(q, m))),
            "kl_real_to_pred": float(stats.entropy(q, p)), "kl_pred_to_real": float(stats.entropy(p, q)),
            "symmetric_kl": float(stats.entropy(q, p) + stats.entropy(p, q)),
            "hellinger": float(np.sqrt(((np.sqrt(p) - np.sqrt(q)) ** 2).sum()) / np.sqrt(2))}


def models_to_evaluate(root, arms, stages):
    out = []
    for arm in arms:
        for st in stages:
            f = Path(root) / "selection" / f"arm{arm}" / st / "best_config.json"
            if f.exists():
                s = json.load(open(f))
                out.append({"arm": arm, "stage": st, "run_name": s["run_name"],
                            "checkpoint": s["checkpoint"], "selection_score": s.get("score")})
            else:
                log.warning(f"no selection for arm {arm} {st} ({f}) - skipped")
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", required=True, help="revisions/R1.2_v_fixed_config")
    ap.add_argument("--test-h5ad", required=True)
    ap.add_argument("--bands-csv", required=True)
    ap.add_argument("--classifier", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--arms", default="A,B")
    ap.add_argument("--stages", default=",".join(STAGES))
    ap.add_argument("--seeds", default="0,1,2")
    ap.add_argument("--num-samples", type=int, default=20_000)
    ap.add_argument("--num-time-steps", type=int, default=1000)
    ap.add_argument("--n-dist", type=int, default=2000)
    ap.add_argument("--min-replicate-cells", type=int, default=1000,
                    help="replicate wells with fewer cells are ignored when building the noise floor")
    ap.add_argument("--nn-table", default=None, help="nearest training design per design/pool/stage")
    ap.add_argument("--nn-source-h5ad", default=None, help="file holding the measured cells of every training design")
    ap.add_argument("--nn-cells", type=int, default=20_000)
    ap.add_argument("--ct-min-cells", type=int, default=200,
                    help="per-cell-type metrics only for types with at least this many cells on both sides")
    ap.add_argument("--ct-max-cells", type=int, default=1000,
                    help="per-cell-type metrics subsample at most this many cells per side")
    ap.add_argument("--designs", default=None,
                    help="comma-separated test designs to evaluate (default: every design in the test file)")
    ap.add_argument("--models-json", default=None,
                    help="evaluate exactly the models listed in this JSON file instead of discovering them "
                         "under <root>/selection/arm*/<stage>/best_config.json. A list of objects with keys "
                         "arm, stage, run_name, checkpoint (the R2 subsampling experiment uses it to score "
                         "models laid out by tag/step rather than by arm/stage). Absent from every existing "
                         "launcher, so the default path is unchanged.")
    ap.add_argument("--require-complete", action="store_true",
                    help="fail unless every arm/stage of the experiment has a selection")
    a = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    out = Path(a.out_dir)
    (out / "figures").mkdir(parents=True, exist_ok=True)
    seeds = [int(s) for s in a.seeds.split(",")]
    rng = np.random.default_rng(0)
    ct_rng = np.random.default_rng(1)   # per-cell-type subsampling only: leaves rng's stream untouched

    missing = []            # reported in the run metadata; stays empty when --models-json is used
    if a.models_json:
        models = json.load(open(a.models_json))
        need = {"arm", "stage", "run_name", "checkpoint"}
        for m in models:
            if not need <= set(m):
                raise SystemExit(f"--models-json entry missing {sorted(need - set(m))}: {m}")
            if not Path(m["checkpoint"]).exists():
                raise SystemExit(f"checkpoint missing: {m['checkpoint']}")
        log.info(f"models taken from {a.models_json}; selection discovery and the completeness "
                 f"check are skipped")
    else:
        models = models_to_evaluate(a.root, a.arms.split(","), a.stages.split(","))
        expected = [("A", s) for s in STAGES] + [("B", s) for s in STAGES[1:]]
        missing = [f"arm{x}/{s}" for x, s in expected if not any(m["arm"] == x and m["stage"] == s for m in models)]
        if missing:
            msg = f"missing selections: {missing}"
            if a.require_complete:
                raise SystemExit(f"ERROR: {msg}. The protocol evaluates the hold-out only once all trainings "
                                 f"are finished; rerun without --require-complete only for a partial check.")
            log.warning(msg)
    log.info(f"evaluating {len(models)} models: " + ", ".join(f"arm{m['arm']}/{m['stage']}" for m in models))

    bands = pd.read_csv(a.bands_csv).set_index("design")["band"].to_dict()
    adata = ad.read_h5ad(a.test_h5ad, backed="r")
    obs = adata.obs.copy()
    obs["experiment_number"] = obs["experiment_number"].astype(int)
    designs = sorted(obs["experiment_number"].unique())
    cond = obs.groupby("experiment_number")[PROTOCOL_COLUMNS].first().astype(float).loc[designs]
    log.info(f"hold-out designs {designs}; bands {[bands.get(d) for d in designs]}")

    with h5py.File(a.test_h5ad, "r") as f:
        X_real = f["X"][:].astype(np.float64)
        names = list(f["obs"].attrs["column-order"])
        var = read_elem(f["var"]).index.astype(str)
    scatter_cols = [n for n in names if n.startswith(("FSC", "SSC")) or " :: FSC" in n or " :: SSC" in n]
    with h5py.File(a.test_h5ad, "r") as f:
        S_real = np.stack([read_elem(f["obs"][c]) for c in scatter_cols], axis=1).astype(np.float64)
    if a.designs:   # restrict the test set (z-scoring below then uses the restricted cells)
        want = [int(x) for x in a.designs.split(",")]
        if set(want) - set(designs):
            raise SystemExit(f"designs not in the test file: {sorted(set(want) - set(designs))}")
        keep = obs["experiment_number"].isin(want).values
        X_real, S_real, obs = X_real[keep], S_real[keep], obs.loc[keep].copy()
        designs, cond = sorted(want), cond.loc[sorted(want)]
        log.info(f"test set restricted to {designs} ({int(keep.sum())} cells)")
    log.info(f"measured cells {X_real.shape}, scatter {S_real.shape} ({scatter_cols})")
    z_mu, z_sd = X_real.mean(0), X_real.std(0)
    zs = lambda x: (x - z_mu) / z_sd

    # classifier retrained without the hold-out designs
    with hydra.initialize_config_dir(config_dir=str(REPO / "inverse/loss_guidance/config"), version_base=None):
        cfg0 = hydra.compose(config_name="run_inverse",
                             overrides=["annotation=bloodplus_loop3", "paths=loop4_replicate",
                                        f"paths.ct_classifier_path={a.classifier}"])
    if list(cfg0.annotation.protocol_columns) != PROTOCOL_COLUMNS:
        raise ValueError("unexpected protocol columns")

    rows, pm_rows, comp_rows, ct_rows, floor_how = [], [], [], [], {}

    def record(design, arm, stage, run_name, seed, x_raw, s_raw, real_mask, clf_fn, classes):
        x_real = X_real[real_mask]
        dm, pmk = dist_metrics(zs(x_raw), zs(x_real), rng, a.n_dist, var)
        lab_p, lab_r = clf_fn(x_raw, s_raw), clf_fn(x_real, S_real[real_mask])
        n_p, n_r = np.bincount(lab_p, minlength=len(classes)), np.bincount(lab_r, minlength=len(classes))
        cm = comp_metrics(n_p.astype(float), n_r.astype(float))
        key = {"design": design, "arm": arm, "stage": stage, "run_name": run_name, "seed": seed}
        for k, ct in enumerate(classes):
            comp_rows.append({**key, "cell_type": ct, "n_pred": int(n_p[k]), "n_real": int(n_r[k]),
                              "frac_pred": n_p[k] / n_p.sum(), "frac_real": n_r[k] / n_r.sum()})
            if min(n_p[k], n_r[k]) < a.ct_min_cells:
                continue
            ip, ir = np.where(lab_p == k)[0], np.where(lab_r == k)[0]
            ip = ct_rng.choice(ip, min(len(ip), a.ct_max_cells), replace=False)
            ir = ct_rng.choice(ir, min(len(ir), a.ct_max_cells), replace=False)
            zp, zr = zs(x_raw[ip]), zs(x_real[ir])
            ct_rows.append({**key, "cell_type": ct, "n_pred": int(n_p[k]), "n_real": int(n_r[k]),
                            "energy_distance": float(compute_e_distance(zp, zr, metric="euclidean")),
                            "marker_w1": float(np.mean([stats.wasserstein_distance(zp[:, j], zr[:, j])
                                                        for j in range(zr.shape[1])]))})
        for k, v in {**dm, **cm}.items():
            rows.append({"design": design, "band": bands.get(design), "arm": arm, "stage": stage,
                         "run_name": run_name, "seed": seed, "metric": k, "value": v})
        for k, vals in pmk.items():
            for mk, v in zip(var, vals):
                pm_rows.append({"design": design, "arm": arm, "stage": stage, "seed": seed,
                                "metric": k, "marker": mk, "value": v})

    for mi, m in enumerate(models):
        log.info(f"[{mi + 1}/{len(models)}] arm{m['arm']} {m['stage']} {m['run_name']}")
        with hydra.initialize_config_dir(config_dir=str(REPO / "inverse/loss_guidance/config"), version_base=None):
            cfg = hydra.compose(config_name="run_inverse",
                                overrides=["annotation=bloodplus_loop3", "paths=loop4_replicate",
                                           f"paths.perturbation_prediction_path={m['checkpoint']}",
                                           f"paths.ct_classifier_path={a.classifier}"])
        fwd, (fm, clf) = get_forward_model(cfg, logger=log)
        fm.velocity_field.eval()
        clf.target_prediction_model.eval()
        tad = clf.train_data.adata
        classes = np.array(LabelEncoder().fit(tad.obs["cell_type"].values).classes_.tolist())
        cidx = var.get_indexer(tad.var_names.astype(str))
        ch_c, sc_c = tad.uns["X_channel_params"], tad.uns["X_scatter_params"]
        dev = getattr(clf, "device", "cpu")

        def clf_fn(x_raw, s_raw):
            xx = np.concatenate([(x_raw[:, cidx] - ch_c["mean"]) / ch_c["std"],
                                 (s_raw - sc_c["mean"]) / sc_c["std"]], 1)
            p = np.concatenate([clf.predict(torch.from_numpy(xx[i:i + 8192].astype(np.float32)).to(dev))
                                ["cell_type"].argmax(1).cpu().numpy() for i in range(0, len(xx), 8192)])
            return p   # per-cell labels; record() counts them

        if mi == 0:   # noise floor once, with the same classifier
            for d in designs:
                msk = (obs["experiment_number"] == d).values
                if "replicate" in obs:
                    counts = obs.loc[msk, "replicate"].astype(str).value_counts()
                    reps = sorted(counts[counts >= a.min_replicate_cells].index)
                    dropped = sorted(counts[counts < a.min_replicate_cells].to_dict().items())
                else:
                    reps, dropped = [], []
                if dropped:
                    log.warning(f"design {d}: replicate wells with fewer than {a.min_replicate_cells} "
                                f"cells ignored for the noise floor: {dropped}")
                if len(reps) >= 2:
                    ha = msk & obs["replicate"].astype(str).isin(reps[0::2]).values
                    hb = msk & obs["replicate"].astype(str).isin(reps[1::2]).values
                    how = f"replicates {reps[0::2]} vs {reps[1::2]}"
                else:
                    perm = rng.permutation(np.where(msk)[0])
                    ha = np.zeros(len(msk), bool); hb = np.zeros(len(msk), bool)
                    ha[perm[: len(perm) // 2]] = True; hb[perm[len(perm) // 2:]] = True
                    how = "random halves"
                log.info(f"noise floor {d}: {how} (n={int(ha.sum())} vs {int(hb.sum())} cells)")
                floor_how[str(int(d))] = {"split": how, "n_half_a": int(ha.sum()), "n_half_b": int(hb.sum()),
                                "usable_replicates": len(reps),
                                "ignored_replicates": {k: int(v) for k, v in dropped}}
                record(d, "noise floor", "-", "-", -1, X_real[ha], S_real[ha], hb, clf_fn, classes)

            if a.nn_table:   # nearest-neighbour baseline, once, with the same classifier
                nnt = pd.read_csv(a.nn_table)
                nnt = nnt[nnt.design.isin(designs)]
                with h5py.File(a.nn_source_h5ad, "r") as f:
                    src_design = read_elem(f["obs"]["experiment_number"]).astype(int)
                    src_design = np.asarray(src_design)
                    if list(read_elem(f["var"]).index.astype(str)) != list(var):
                        raise ValueError("marker order differs between the NN source and the test file")
                    for (d, nd), grp in nnt.groupby(["design", "nearest"]):
                        idx = np.where(src_design == nd)[0]
                        if len(idx) == 0:
                            raise ValueError(f"nearest design {nd} of {d} not found in {a.nn_source_h5ad}")
                        idx = np.sort(rng.choice(idx, min(len(idx), a.nn_cells), replace=False))
                        lo, hi = idx[0], idx[-1] + 1
                        if hi - lo <= 5_000_000:
                            xb = f["X"][lo:hi][idx - lo].astype(np.float64)
                            sb = np.stack([f["obs"][c][lo:hi][idx - lo] for c in scatter_cols], 1).astype(np.float64)
                        else:
                            xb = f["X"][idx].astype(np.float64)
                            sb = np.stack([f["obs"][c][idx] for c in scatter_cols], 1).astype(np.float64)
                        lists = (rows, comp_rows, ct_rows)
                        n0s = [len(L) for L in lists]
                        record(d, "NN", "-", f"nearest {nd}", -1, xb, sb,
                               (obs["experiment_number"] == d).values, clf_fn, classes)
                        for L, n0 in zip(lists, n0s):
                            new = L[n0:]
                            del L[n0:]
                            for g in grp.itertuples():   # same cells for every pool/stage with this nearest design
                                for r in new:
                                    L.append({**r, "arm": f"NN-{g.pool}", "stage": g.stage})
                        log.info(f"NN baseline {d}: nearest {nd} ({len(idx)} cells) for "
                                 f"{sorted(set(zip(grp.pool, grp.stage)))}")

        for s in seeds:
            torch.manual_seed(s)
            np.random.seed(s)
            pred = generate_with_condition(np.log1p(cond.values), fwd, a.num_time_steps,
                                           {"method": "euler", "atol": 5e-5, "rtol": 5e-5}, None,
                                           num_samples=a.num_samples, logger=log,
                                           cell_type_column="cell_type")
            p = fm.train_data.adata.uns
            xc = pred["X_channel"] * p["X_channel_params"]["std"] + p["X_channel_params"]["mean"]
            xsc = pred["X_scatter"] * p["X_scatter_params"]["std"] + p["X_scatter_params"]["mean"]
            for i, d in enumerate(designs):
                record(d, m["arm"], m["stage"], m["run_name"], s, xc[:, i], xsc[:, i],
                       (obs["experiment_number"] == d).values, clf_fn, classes)
            log.info(f"  seed {s} done")
        del fwd, fm, clf
        torch.cuda.empty_cache()

    df = pd.DataFrame(rows)
    df.to_csv(out / "metrics_long.csv", index=False)
    pd.DataFrame(pm_rows).to_csv(out / "per_marker_long.csv", index=False)
    pd.DataFrame(comp_rows).to_csv(out / "composition_long.csv", index=False)
    pd.DataFrame(ct_rows).to_csv(out / "ct_metrics_long.csv", index=False)

    mdl = df[df.arm != "noise floor"]
    per_design = (mdl.groupby(["arm", "stage", "design", "band", "metric"])["value"]
                  .agg(["mean", "std", "size"]).reset_index()
                  .rename(columns={"mean": "value_mean", "std": "seed_sd", "size": "n_seeds"}))
    per_design.to_csv(out / "per_design.csv", index=False)

    # stage trend per arm: median over designs, and how many designs improve from the previous stage
    trend = per_design.pivot_table(index=["arm", "metric", "design"], columns="stage", values="value_mean")
    trend.to_csv(out / "stage_trend_per_design.csv")
    summ = per_design.groupby(["arm", "stage", "metric"])["value_mean"].agg(["median", "min", "max"]).reset_index()
    summ.to_csv(out / "stage_trend_summary.csv", index=False)

    # arm A vs arm B at each stage, paired by design
    wide = per_design.pivot_table(index=["stage", "design", "band", "metric"], columns="arm",
                                  values="value_mean").reset_index()
    if {"A", "B"} <= set(wide.columns):
        wide["A_minus_B"] = wide["A"] - wide["B"]
        wide["A_better"] = np.where(wide.metric.isin(LOWER_IS_BETTER), wide.A_minus_B < 0, wide.A_minus_B > 0)
        wide.loc[wide.metric == "c2st_auc", "A_better"] = ((wide.A - 0.5).abs() < (wide.B - 0.5).abs())
        wide.to_csv(out / "arm_comparison_per_design.csv", index=False)
        arm = wide.groupby(["stage", "metric"]).agg(
            n_designs=("design", "size"), designs_A_better=("A_better", "sum"),
            median_A=("A", "median"), median_B=("B", "median"),
            median_difference=("A_minus_B", "median")).reset_index()
        arm.to_csv(out / "arm_comparison_summary.csv", index=False)
        band = wide.groupby(["band", "stage", "metric"]).agg(
            n_designs=("design", "size"), designs_A_better=("A_better", "sum"),
            median_difference=("A_minus_B", "median")).reset_index()
        band.to_csv(out / "arm_comparison_by_band.csv", index=False)

    # model against the nearest-neighbour baseline of its own training pool, paired by design
    if a.nn_table:
        pool_of = {"A": "NN-AB", "B": "NN-AB", "C": "NN-C"}
        pv = per_design.pivot_table(index=["stage", "design", "band", "metric"], columns="arm",
                                    values="value_mean").reset_index()
        comp = []
        for armk, nnk in pool_of.items():
            if armk not in pv or nnk not in pv:
                continue
            c = pv[["stage", "design", "band", "metric", armk, nnk]].dropna().rename(
                columns={armk: "model", nnk: "nn_baseline"})
            c.insert(0, "arm", armk)
            comp.append(c)
        if comp:
            comp = pd.concat(comp)
            comp["model_minus_nn"] = comp.model - comp.nn_baseline
            comp["model_better"] = np.where(comp.metric.isin(LOWER_IS_BETTER), comp.model_minus_nn < 0,
                                            comp.model_minus_nn > 0)
            comp.loc[comp.metric == "c2st_auc", "model_better"] = (
                (comp.model - 0.5).abs() < (comp.nn_baseline - 0.5).abs())
            comp.to_csv(out / "baseline_comparison_per_design.csv", index=False)
            comp.groupby(["arm", "stage", "metric"]).agg(
                n_designs=("design", "size"), designs_model_better=("model_better", "sum"),
                median_model=("model", "median"), median_nn=("nn_baseline", "median"),
                median_difference=("model_minus_nn", "median")).reset_index().to_csv(
                out / "baseline_comparison_summary.csv", index=False)

    nf = df[df.arm == "noise floor"].groupby(["design", "metric"])["value"].mean().rename("noise_floor")
    nf.to_csv(out / "noise_floor.csv")

    json.dump({"args": vars(a), "models": models, "designs": designs,
               "bands": {str(d): bands.get(d) for d in designs}, "seeds": seeds,
               "missing_selections": missing, "noise_floor_construction": floor_how,
               "sampling_units": {"design": len(designs), "seed": len(seeds),
                                  "note": "designs are the unit of the comparisons; seeds are synthetic "
                                          "sampling of the same model, not biological replicates"}},
              open(out / "run_info.json", "w"), indent=2, default=str)

    show = ["energy_distance", "mmd", "c2st_auc", "marker_w1", "jensen_shannon", "mean_mae"]
    fig, axes = plt.subplots(2, 3, figsize=(14, 7.5))
    order = [s for s in STAGES if s in per_design.stage.unique()]
    for ax, met in zip(axes.flat, show):
        for armk, col in (("A", "#780000"), ("B", "#669bbc")):
            sub = per_design[(per_design.metric == met) & (per_design.arm == armk)]
            if sub.empty:
                continue
            g = sub.groupby("stage")["value_mean"]
            med = g.median().reindex(order)
            ax.plot(range(len(order)), med.values, "o-", color=col, label=f"arm {armk}")
            for d, sd in sub.groupby("design"):
                ax.plot(range(len(order)), sd.set_index("stage")["value_mean"].reindex(order).values,
                        color=col, alpha=0.18, linewidth=0.8)
        v = nf.reset_index(); v = v[v.metric == met]["noise_floor"]
        if len(v):
            ax.axhline(v.median(), color="0.4", linestyle="--", linewidth=1, label="noise floor")
        ax.set_xticks(range(len(order))); ax.set_xticklabels(order)
        ax.set_title(met.replace("_", " "), fontsize=10)
    axes.flat[0].legend(fontsize=8, frameon=False)
    fig.suptitle("Hold-out error by training stage: re-selected (A) vs frozen (B)", fontsize=12)
    fig.tight_layout()
    fig.savefig(out / "figures" / "holdout_stage_trend.png", dpi=200)
    plt.close(fig)
    log.info(f"done -> {out}")


if __name__ == "__main__":
    main()
