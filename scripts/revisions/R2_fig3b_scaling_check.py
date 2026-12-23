"""Referee comment on the design distance (Fig. 3B): does the picture depend on how reagents are scaled?

Fig. 3B (data_notebooks/loop2/data_analysis/make_figures_loop0_inverse.ipynb, cells 20-63) is a PCA fitted on the
measured designs of the Loop 1 data file, on log1p(concentration) in native units, without per-reagent scaling
(scale_data = False); Loop 0 and Loop 1 MgkPro candidates (top 5% predicted late_MgkPro, within bounds with a 10%
margin) are projected onto it, with design 210 marked. This reproduces that selection exactly and redoes the PCA
under three scalings of the same log1p values:
  log1p       as in the paper (no scaling);
  standard    log1p, then z-scored per reagent on the measured designs (the notebook's scale_data=True switch);
  log_max     each dose log1p / its max log1p over the measured designs, O2 and days min-max (R1.2.v distance).
For each scaling: the 2D PCA (figure), explained variance, loadings, and, in the full 15-D space (not the PCs),
the distance of every Loop 0 and Loop 1 candidate to design 210 and to its nearest measured design.
Writes to --out-dir. Reads candidates and the obs of the Loop 1 data file only.
"""
import argparse
import os
from pathlib import Path

import h5py
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import yaml
from anndata.io import read_elem
from scipy.spatial.distance import cdist
from scipy.stats import mannwhitneyu, spearmanr
from sklearn.decomposition import PCA

REPO = Path(__file__).resolve().parents[2]
PF = REPO / "project_folder"
TARGET = "late_MgkPro"
COL = {"Measured": "#264653", "Loop 0": "#2a9d8f", "Loop 1": "#e76f51"}


def load_candidates(base, target):   # notebook cell 15
    recs = []
    for mode in os.listdir(base):
        d = os.path.join(base, mode, target)
        if not os.path.isdir(d):
            continue
        for run in os.listdir(d):
            f = os.path.join(d, run, "uncertainty_annotation", "candidates_with_uncertainties.csv")
            if os.path.exists(f):
                df = pd.read_csv(f)
                df["run"], df["opt_mode"] = run, mode
                recs.append(df)
    return pd.concat(recs, ignore_index=True)


def select(cands, cols, lb, ub, margin=0.1, pct=95):   # notebook cells 17, 22, 24
    ok = np.ones(len(cands), bool)
    for c in cols:
        ok &= (cands[c] <= ub[c] * (1 + margin)).values & (cands[c] >= lb[c] * (1 - margin)).values
    thr = np.percentile(cands[f"{TARGET}_prop"].values, pct)
    return cands[ok & (cands[f"{TARGET}_prop"] > thr).values]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out-dir", default=PF / "revisions/R2_fig3b_scaling")
    a = ap.parse_args()
    out = Path(a.out_dir)
    out.mkdir(parents=True, exist_ok=True)

    cols = yaml.safe_load(open(REPO / "forward/conditional_model/flow_matching/config/annotation/bloodplus.yaml"))["protocol_columns"]
    cons = yaml.safe_load(open(REPO / "inverse/loss_guidance/config/constraints/default_all_cols.yaml"))
    lb, ub = cons["lbound_dict"], cons["ubound_dict"]
    c0 = select(load_candidates(PF / "output/inverse/loss_guidance/bloodplus_inverse_fm_old_measurements_official", TARGET), cols, lb, ub)
    c1 = select(load_candidates(PF / "output/inverse/loss_guidance/bloodplus_inverse_fm_official", TARGET), cols, lb, ub)
    resc = [f"{c}:rescaled" for c in cols]
    for name, c in (("Loop 0", c0), ("Loop 1", c1)):
        dev = np.abs(np.log1p(c[cols].values.astype(float)) - c[resc].values.astype(float)).max()
        print(f"{name}: {len(c)} candidates; max |log1p(raw) - rescaled| = {dev:.2e}")
        if dev > 1e-3:
            raise ValueError(f"{name}: ':rescaled' columns are not log1p of the raw columns")
    X0, X1 = c0[resc].values.astype(float), c1[resc].values.astype(float)

    with h5py.File(PF / "output/loops/data/loop1/adata_full.h5ad", "r") as f:
        obs = pd.DataFrame({c: np.asarray(read_elem(f["obs"][c])) for c in cols + ["experiment_number"]})
    obs["experiment_number"] = obs["experiment_number"].astype(int)
    des = obs.groupby("experiment_number")[cols].first().astype(float)
    Xr_raw = np.unique(obs[cols].astype(float).values, axis=0)   # as the notebook (unique condition vectors)
    Xr = np.log1p(Xr_raw)
    x210 = np.log1p(des.loc[210].values)
    print(f"measured: {len(des)} designs, {len(Xr)} unique condition vectors")

    dose = [i for i, c in enumerate(cols) if not c.startswith(("o2", "days"))]
    lin = [i for i in range(len(cols)) if i not in dose]
    mu, sd = Xr.mean(0), Xr.std(0)
    sd[sd == 0] = 1
    mx = Xr.max(0)
    mx[mx == 0] = 1
    lo_raw, hi_raw = Xr_raw.min(0), Xr_raw.max(0)

    def log_max(X):
        Y = X.copy()
        Y[:, dose] = X[:, dose] / mx[dose]
        raw = np.expm1(X[:, lin])
        Y[:, lin] = (raw - lo_raw[lin]) / np.where(hi_raw[lin] > lo_raw[lin], hi_raw[lin] - lo_raw[lin], 1)
        return Y

    scalings = {"log1p (paper)": lambda X: X, "standardised log1p": lambda X: (X - mu) / sd, "log_max": log_max}

    fig, axes = plt.subplots(1, 3, figsize=(15, 4.6))
    summ, load_rows, dist_rows = [], [], []
    ref_d = None
    for ax, (name, fn) in zip(axes, scalings.items()):
        R, A0, A1, t210 = fn(Xr), fn(X0), fn(X1), fn(x210[None])[0]
        pca = PCA(2).fit(R)
        P, P0, P1, p210 = pca.transform(R), pca.transform(A0), pca.transform(A1), pca.transform(t210[None])[0]
        ax.scatter(P[:, 0], P[:, 1], s=22, color=COL["Measured"], alpha=0.6, edgecolor="none", label="Measured")
        ax.scatter(P1[:, 0], P1[:, 1], s=18, color=COL["Loop 1"], edgecolor="k", lw=0.3, label="Loop 1", zorder=2)
        ax.scatter(P0[:, 0], P0[:, 1], s=18, color=COL["Loop 0"], edgecolor="k", lw=0.3, label="Loop 0", zorder=3)
        ax.scatter(*p210, marker="*", s=220, color="#f4a261", edgecolor="k", lw=1, label="Exp. 210", zorder=4)
        ev = pca.explained_variance_ratio_
        ax.set_title(f"{name}\nPC1 {ev[0]:.0%}, PC2 {ev[1]:.0%}", fontsize=10)
        ax.set_xticks([]); ax.set_yticks([])
        # full-space distances
        d0, d1 = np.linalg.norm(A0 - t210, axis=1), np.linalg.norm(A1 - t210, axis=1)
        n0, n1 = cdist(A0, R).min(1), cdist(A1, R).min(1)
        p = mannwhitneyu(d1, d0, alternative="less").pvalue
        summ.append({"scaling": name, "PC1_var": ev[0], "PC2_var": ev[1],
                     "n_loop0": len(d0), "n_loop1": len(d1),
                     "median_dist_to_210_loop0": np.median(d0), "median_dist_to_210_loop1": np.median(d1),
                     "ratio_loop1_over_loop0": np.median(d1) / np.median(d0), "mannwhitney_p_loop1_closer": p,
                     "median_nn_measured_loop0": np.median(n0), "median_nn_measured_loop1": np.median(n1)})
        for k, c in enumerate(cols):
            load_rows.append({"scaling": name, "reagent": c, "PC1": pca.components_[0, k], "PC2": pca.components_[1, k],
                              "range_in_space": R[:, k].max() - R[:, k].min()})
        # agreement of pairwise distances between measured designs with the paper's space
        dm = cdist(R, R)[np.triu_indices(len(R), 1)]
        if ref_d is None:
            ref_d = dm
        dist_rows.append({"scaling": name, "spearman_vs_paper_pairwise": spearmanr(ref_d, dm)[0]})
    axes[0].legend(fontsize=8, frameon=False, loc="best")
    fig.suptitle("Fig. 3B under three reagent scalings (PCA fitted on measured designs)", fontsize=11)
    fig.tight_layout()
    fig.savefig(out / "fig3b_scalings.png", dpi=200)
    fig.savefig(out / "fig3b_scalings.svg")

    s = pd.DataFrame(summ).merge(pd.DataFrame(dist_rows), on="scaling")
    s.to_csv(out / "summary.csv", index=False)
    L = pd.DataFrame(load_rows)
    L.to_csv(out / "loadings.csv", index=False)
    pd.set_option("display.width", 250)
    print(s.round(4).to_string(index=False))
    print("\nper-reagent range in each space (how much weight a reagent can carry):")
    print(L.pivot(index="reagent", columns="scaling", values="range_in_space").round(2).to_string())
    print("\nwritten to", out)


if __name__ == "__main__":
    main()
