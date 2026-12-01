"""Referee comment R1.2.iii: design-level, distribution-sensitive evaluation of the Loop 1 and
Loop 2 forward models on the four Loop 2 held-out designs (248 MgkPro, 249 EryPro, 250 pHSC,
251 Pre-ProB), with paired before/after changes.

Models are those of the paper (see R1.2_reproduce_loop2_heldout.py): Loop 1 eager-feather-1,
Loop 2 fresh-bee-21. For every design and seed each model generates cells, which are compared
with the measured held-out cells. Metrics (fixed in advance, identical for every design):

  1. Distribution of cells, in standardised marker space (20 markers, one z-score for all
     sources, from the pooled measured held-out cells): energy distance (Euclidean), 2-Wasserstein
     (exact OT), multi-scale RBF MMD, classifier two-sample test (C2ST, cross-validated AUC;
     0.5 = indistinguishable).
  2. Per-marker distributions (standardised markers): 1-Wasserstein, Kolmogorov-Smirnov statistic,
     Jensen-Shannon divergence of histograms; mean over markers, and per marker.
  3. Cell-type composition, with one common classifier (easy-monkey-341) applied to measured and
     generated cells: Aitchison, total variation, Jensen-Shannon, KL both ways, symmetric KL,
     Hellinger, and the absolute error on the design's target population.
  4. Marker statistics (standardised markers): mean absolute error, RMSE, Lin's concordance and
     Pearson correlation of per-marker means and SDs.

References, computed with the same metrics and sample sizes:
  - noise floor: measured cells split into two halves by replicate wells;
  - naive baseline: the measured cells of the design nearest to the held-out design (Euclidean on
    standardised log1p design parameters) among the designs each model was trained on.

Seeds are generation seeds: their spread is synthetic sampling variability, not biological
replication. Writes only to --out-dir.
"""

import argparse
import importlib.util
import json
import logging
from pathlib import Path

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
import seaborn as sns  # noqa: E402

HERE = Path(__file__).parent


def _load(name, file):
    spec = importlib.util.spec_from_file_location(name, HERE / file)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


rep2 = _load("rep2", "R1.2_reproduce_loop2_heldout.py")   # compose(), checkpoints, REPO, TARGETS
repro = _load("repro", "R1.1_donor_reproducibility.py")   # composition_metrics, read_rows, style, save
lab = _load("lab", "R1.1_label_all_wells.py")              # load_classifier

from experiment_utils import generate_with_condition, get_forward_model  # noqa: E402
from labcompass.metrics import compute_e_distance, compute_mmd, compute_wasserstein_distance  # noqa: E402

log = logging.getLogger("R1.2iii")
REPO = rep2.REPO
PF = REPO / "project_folder"
CLASSIFIER = PF / "output/checkpoints/cell_type_classifier/2026-04-08_00-00-38/easy-monkey-341_TargetPredictionModel.pkl"
TRAIN_SETS = {"Loop 1": PF / "output/loops/data/loop1/adata_500k.h5ad",
              "Loop 2": PF / "output/loops/data/loop2/replicate/adata_500k.h5ad"}
ALL_DESIGNS = PF / "output/loops/data/loop5/adata_500k.h5ad"
HELDOUT = PF / "output/loops/data/loop2p5/replicate/adata_500k_residual.h5ad"
TARGET = {248: "late_MgkPro", 249: "EryPro", 250: "HSCs", 251: "preProB"}
LOWER_IS_BETTER = {"energy_distance", "wasserstein_2", "mmd", "c2st_auc", "marker_w1", "marker_ks", "marker_js",
                   "aitchison", "total_variation", "jensen_shannon", "kl_real_to_pred", "kl_pred_to_real",
                   "symmetric_kl", "hellinger", "target_abs_error", "mean_mae", "mean_rmse", "sd_mae", "sd_rmse"}


# ----------------------------------------------------------------- data helpers
def obs_cols(path, cols):
    with h5py.File(path, "r") as f:
        df = pd.DataFrame({c: (read_elem(f["obs"][c]) if c in f["obs"] else np.zeros(f["obs"][cols[0]].shape[0]))
                           for c in cols})
    for c in df.columns:
        if isinstance(df[c].dtype, pd.CategoricalDtype):
            df[c] = df[c].astype(str)
    return df


def read_cells(path, rows, scatter_cols):
    with h5py.File(path, "r") as f:
        x = repro.read_rows(f["X"], rows).astype(np.float64)
        names = list(f["obs"].attrs["column-order"])
        sc_full = [next(n for n in names if n == s or n.endswith(" :: " + s)) for s in scatter_cols]
        s = np.stack([repro.read_rows(f["obs"][c], rows) for c in sc_full], axis=1).astype(np.float64)
        var = read_elem(f["var"]).index.astype(str)
    return x, s, var


# ----------------------------------------------------------------- metrics
def lin_ccc(a, b):
    ma, mb = a.mean(), b.mean()
    return 2 * np.cov(a, b, bias=True)[0, 1] / (a.var() + b.var() + (ma - mb) ** 2)


def c2st(a, b, rng, n=3000):
    n = min(n, len(a), len(b))
    xa, xb = a[rng.choice(len(a), n, replace=False)], b[rng.choice(len(b), n, replace=False)]
    X, y = np.concatenate([xa, xb]), np.r_[np.zeros(n), np.ones(n)]
    clf = HistGradientBoostingClassifier(max_iter=200, random_state=0)
    return float(cross_val_score(clf, X, y, cv=StratifiedKFold(5, shuffle=True, random_state=0), scoring="roc_auc").mean())


def dist_metrics(pred, real, rng, n_dist):
    n = min(n_dist, len(pred), len(real))
    p, r = pred[rng.choice(len(pred), n, replace=False)], real[rng.choice(len(real), n, replace=False)]
    out = {"energy_distance": float(compute_e_distance(p, r, metric="euclidean")),
           "wasserstein_2": float(compute_wasserstein_distance(torch.from_numpy(p), torch.from_numpy(r), method="exact")),
           "mmd": float(compute_mmd(p, r)),
           "c2st_auc": c2st(pred, real, rng)}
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
    per_marker = {"w1": w1, "ks": ks, "js": js}
    pm, rm, ps, rs = pred.mean(0), real.mean(0), pred.std(0), real.std(0)
    out.update({"mean_mae": float(np.abs(pm - rm).mean()), "mean_rmse": float(np.sqrt(((pm - rm) ** 2).mean())),
                "mean_ccc": float(lin_ccc(rm, pm)), "mean_pearson": float(stats.pearsonr(rm, pm)[0]),
                "sd_mae": float(np.abs(ps - rs).mean()), "sd_rmse": float(np.sqrt(((ps - rs) ** 2).mean())),
                "sd_ccc": float(lin_ccc(rs, ps)), "sd_pearson": float(stats.pearsonr(rs, ps)[0])})
    return out, per_marker


def comp_metrics(c_pred, c_real, classes, target, pseudocount=0.5):
    m = repro.composition_metrics(c_real.astype(float), c_pred.astype(float), pseudocount)
    t = list(classes).index(target)
    return {"aitchison": m["aitchison"], "total_variation": m["total_variation"],
            "jensen_shannon": m["jensen_shannon"], "kl_real_to_pred": m["kl_a_to_b"],
            "kl_pred_to_real": m["kl_b_to_a"], "symmetric_kl": m["symmetric_kl"], "hellinger": m["hellinger"],
            "target_abs_error": float(abs(c_pred[t] / c_pred.sum() - c_real[t] / c_real.sum())),
            "target_prop_pred": float(c_pred[t] / c_pred.sum()), "target_prop_real": float(c_real[t] / c_real.sum())}


# ----------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--seeds", default="0,1,2,3,4")
    ap.add_argument("--num-samples", type=int, default=20_000)
    ap.add_argument("--num-time-steps", type=int, default=1000)
    ap.add_argument("--n-dist", type=int, default=2000, help="cells per side for energy/Wasserstein/MMD")
    ap.add_argument("--baseline-cells", type=int, default=20_000)
    a = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    out = Path(a.out_dir)
    (out / "figures").mkdir(parents=True, exist_ok=True)
    seeds = [int(s) for s in a.seeds.split(",")]
    rng = np.random.default_rng(0)

    cfg1 = rep2.compose("bloodplus")
    cfg2 = rep2.compose("bloodplus_loop2", override_fm=rep2.LOOP2_FM)
    scatter_cols, protocol_cols = list(cfg1.annotation.scatter_columns), list(cfg1.annotation.protocol_columns)

    # held-out measured cells
    meta = obs_cols(HELDOUT, ["experiment_number", "replicate"] + protocol_cols)
    meta["experiment_number"] = meta["experiment_number"].astype(int)
    X_real, S_real, var = read_cells(HELDOUT, np.arange(len(meta)), scatter_cols)
    designs = sorted(meta["experiment_number"].unique())
    assert designs == [248, 249, 250, 251], designs
    cond = meta.groupby("experiment_number")[protocol_cols].first().astype(float).loc[designs]
    z_mu, z_sd = X_real.mean(0), X_real.std(0)
    zs = lambda x: (x - z_mu) / z_sd
    log.info(f"held-out cells per design: {meta['experiment_number'].value_counts().sort_index().to_dict()}")

    # common classifier
    clf = lab.load_classifier(str(CLASSIFIER))
    tad = clf.train_data.adata
    classes = np.array(LabelEncoder().fit(tad.obs["cell_type"].values).classes_.tolist())
    cidx = var.get_indexer(tad.var_names.astype(str))
    ch_c, sc_c = tad.uns["X_channel_params"], tad.uns["X_scatter_params"]

    def label_counts(x_raw, s_raw):
        xx = np.concatenate([(x_raw[:, cidx] - ch_c["mean"]) / ch_c["std"], (s_raw - sc_c["mean"]) / sc_c["std"]], 1)
        dev = getattr(clf, "device", "cpu")
        p = np.concatenate([clf.predict(torch.from_numpy(xx[i:i + 8192].astype(np.float32)).to(dev))["cell_type"]
                            .argmax(1).cpu().numpy() for i in range(0, len(xx), 8192)])
        return np.bincount(p, minlength=len(classes))

    rows, pm_rows, comp_rows = [], [], []

    def record(design, source, seed, x_raw, s_raw, real_idx=None):
        real_mask = (meta["experiment_number"] == design).values if real_idx is None else real_idx
        dm, pmk = dist_metrics(zs(x_raw), zs(X_real[real_mask]), rng, a.n_dist)
        cm = comp_metrics(label_counts(x_raw, s_raw), label_counts(X_real[real_mask], S_real[real_mask]), classes, TARGET[design])
        for k, v in {**dm, **cm}.items():
            rows.append({"design": design, "source": source, "seed": seed, "metric": k, "value": v})
        for k, vals in pmk.items():
            for mk, v in zip(var, vals):
                pm_rows.append({"design": design, "source": source, "seed": seed, "metric": k, "marker": mk, "value": v})

    # noise floor: split measured cells by replicate wells (alternating), else at random
    for d in designs:
        m = (meta["experiment_number"] == d).values
        reps = sorted(meta.loc[m, "replicate"].unique())
        if len(reps) >= 2:
            half_a = m & meta["replicate"].isin(reps[0::2]).values
            half_b = m & meta["replicate"].isin(reps[1::2]).values
            how = f"replicates {reps[0::2]} vs {reps[1::2]}"
        else:
            perm = rng.permutation(np.where(m)[0])
            half_a, half_b = np.zeros(len(m), bool), np.zeros(len(m), bool)
            half_a[perm[: len(perm) // 2]], half_b[perm[len(perm) // 2:]] = True, True
            how = "random halves"
        log.info(f"noise floor {d}: {how}")
        record(d, "Noise floor (measured half vs half)", -1, X_real[half_a], S_real[half_a], real_idx=half_b)

    # naive baseline: nearest training design per loop
    all_meta = obs_cols(ALL_DESIGNS, ["experiment_number"] + protocol_cols)
    all_meta["experiment_number"] = all_meta["experiment_number"].astype(int)
    all_cond = all_meta.groupby("experiment_number")[protocol_cols].first().astype(float)
    nearest = {}
    for loop, path in TRAIN_SETS.items():
        train = sorted(set(obs_cols(path, ["experiment_number"])["experiment_number"].astype(int)) - set(designs))
        Z = np.log1p(all_cond.loc[train])
        mu, sd = Z.mean(), Z.std(ddof=0).replace(0, 1)
        for d in designs:
            dist = np.sqrt((((np.log1p(cond.loc[d]) - mu) / sd - (Z - mu) / sd) ** 2).sum(1))
            nd = int(dist.idxmin())
            nearest[(loop, d)] = {"design": nd, "distance": float(dist.min()), "n_train_designs": len(train)}
            r = np.where(all_meta["experiment_number"].values == nd)[0]
            r = np.sort(rng.choice(r, min(len(r), a.baseline_cells), replace=False))
            xb, sb, _ = read_cells(ALL_DESIGNS, r, scatter_cols)
            record(d, f"Baseline: nearest {loop} training design", -1, xb, sb)
    log.info(f"nearest training designs: {nearest}")

    # models
    for loop, cfg, col in (("Loop 1", cfg1, "cell_type"), ("Loop 2", cfg2, "cell_type_leiden")):
        log.info(f"loading {cfg.paths.perturbation_prediction_path}")
        fwd, (fm, _) = get_forward_model(cfg, logger=log)
        fm.velocity_field.eval()
        p = fm.train_data.adata.uns
        ch, sp = p["X_channel_params"], p["X_scatter_params"]
        model_vars = fm.train_data.adata.var_names.astype(str)
        assert list(model_vars) == list(var), "marker order differs between model and data"
        for s in seeds:
            torch.manual_seed(s)
            np.random.seed(s)
            pred = generate_with_condition(np.log1p(cond.values), fwd, a.num_time_steps,
                                           {"method": "euler", "atol": 5e-5, "rtol": 5e-5}, None,
                                           num_samples=a.num_samples, logger=log, cell_type_column=col)
            xc = pred["X_channel"] * ch["std"] + ch["mean"]
            xs = pred["X_scatter"] * sp["std"] + sp["mean"]
            for i, d in enumerate(designs):
                record(d, loop, s, xc[:, i], xs[:, i])
            log.info(f"  {loop} seed {s} done")
        del fwd, fm
        torch.cuda.empty_cache()

    # tables -----------------------------------------------------------------------
    df = pd.DataFrame(rows)
    df.to_csv(out / "metrics_long.csv", index=False)
    pd.DataFrame(pm_rows).to_csv(out / "per_marker_long.csv", index=False)
    summ = df.groupby(["design", "metric", "source"])["value"].agg(["mean", "std"]).unstack("source")
    summ.to_csv(out / "metrics_summary.csv")
    mdl = df[df["source"].isin(["Loop 1", "Loop 2"])].pivot_table(index=["design", "metric", "seed"], columns="source", values="value")
    mdl["change"] = mdl["Loop 2"] - mdl["Loop 1"]
    paired = mdl.groupby(["design", "metric"]).agg(
        loop1_mean=("Loop 1", "mean"), loop1_sd=("Loop 1", "std"), loop2_mean=("Loop 2", "mean"),
        loop2_sd=("Loop 2", "std"), change_mean=("change", "mean"), change_sd=("change", "std"))
    better = mdl.reset_index()
    better["improved"] = np.where(better["metric"].isin(LOWER_IS_BETTER), better["change"] < 0, better["change"] > 0)
    better.loc[better["metric"] == "c2st_auc", "improved"] = (
        (better["Loop 2"] - 0.5).abs() < (better["Loop 1"] - 0.5).abs())[better["metric"] == "c2st_auc"]
    paired["seeds_improved"] = better.groupby(["design", "metric"])["improved"].sum()
    paired["n_seeds"] = len(seeds)
    refs = df[~df["source"].isin(["Loop 1", "Loop 2"])].pivot_table(index=["design", "metric"], columns="source", values="value")
    paired.join(refs).to_csv(out / "paired_before_after.csv")
    json.dump({"args": vars(a), "seeds": seeds, "classes": classes.tolist(), "nearest_training_designs":
               {f"{k[0]}|{k[1]}": v for k, v in nearest.items()}, "targets": TARGET}, open(out / "run_info.json", "w"), indent=2)

    # figure -----------------------------------------------------------------------
    repro.style()
    show = ["energy_distance", "wasserstein_2", "mmd", "c2st_auc", "marker_w1", "marker_ks",
            "jensen_shannon", "symmetric_kl", "target_abs_error", "mean_mae", "sd_mae", "mean_ccc"]
    ref_style = {"Noise floor (measured half vs half)": ("0.4", "--"),
                 "Baseline: nearest Loop 1 training design": ("#669bbc", ":"),
                 "Baseline: nearest Loop 2 training design": ("#780000", ":")}
    fig, axes = plt.subplots(3, 4, figsize=(15, 10))
    for ax, m in zip(axes.flat, show):
        sub = df[(df["metric"] == m) & df["source"].isin(["Loop 1", "Loop 2"])]
        sns.pointplot(sub, x="design", y="value", hue="source", palette={"Loop 1": "#669bbc", "Loop 2": "#780000"},
                      dodge=0.3, errorbar="sd", ax=ax, markers="o", linestyles="none", legend=ax is axes.flat[0])
        for k, (c, ls) in ref_style.items():
            r = df[(df["metric"] == m) & (df["source"] == k)].set_index("design")["value"].reindex(designs)
            ax.scatter(np.arange(len(designs)), r.values, marker="_", s=400, color=c, linestyle=ls, label=k if ax is axes.flat[0] else None)
        ax.set_title(m.replace("_", " "))
        ax.set_xlabel("")
        ax.set_ylabel("")
        sns.despine(ax=ax)
    axes.flat[0].legend(fontsize=7, frameon=False)
    fig.tight_layout()
    repro.save(fig, out / "figures", "heldout_metrics_loop1_vs_loop2")
    log.info(f"done -> {out}")


if __name__ == "__main__":
    main()
