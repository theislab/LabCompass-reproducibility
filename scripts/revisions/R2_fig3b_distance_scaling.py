"""Referee comment on the distance metric of Fig. 3B: does it depend on the units and scale of the reagents?

Fig. 3B (forward/conditional_model/flow_matching/notebooks/requested_protocols/plot_model_predictions_bloodplus.ipynb,
cells 11, 34, 49, 53-55) shows, for each new design 205-210, the distribution of

    dist = mean over protocol parameters of ( log1p(new) - log1p(training) )**2

against every other (Loop 0 training) design, taken from the unique protocol vectors of
loop1_annotated_500k.h5ad. That is squared Euclidean distance divided by the number of parameters, in
log1p space and native units, with no per-reagent scaling.

This reproduces the published panel and recomputes it under two scalings of the same log1p values:
  standardised   z-scored per reagent on the training designs (the notebook's own `average_dist_std`,
                 cell 49, which it computes but does not use for this panel);
  log_max        each dose log1p / its maximum log1p over the training designs, O2 and days of culture
                 min-max scaled (the space used for the R1.2.v distances).
The metric form (mean of squared differences) is kept identical, so only the scaling differs.

Outputs in --out-dir: fig3b_distance_scalings.{png,svg} (the three boxplots), per_design.csv (median, IQR
and rank of every design in each space), rank_agreement.csv (Spearman of the per-design medians and of the
full distance matrices against the published space), per_reagent_range.csv. Reads obs only; no cell data,
no models.
"""
import argparse
from pathlib import Path

import h5py
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import yaml
from anndata.io import read_elem
from scipy.stats import spearmanr

REPO = Path(__file__).resolve().parents[2]
PF = REPO / "project_folder"
NEW = [205, 206, 207, 208, 209, 210]
COLORS = {205: "#e76f51", 206: "#f4a261", 207: "#ebbd68", 208: "#2a9d8f", 209: "#286569", 210: "#264653"}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--h5ad", default=PF / "derived/loop1_annotated_500k.h5ad")
    ap.add_argument("--annotation", default=REPO / "forward/conditional_model/flow_matching/config/annotation/bloodplus.yaml")
    ap.add_argument("--out-dir", default=PF / "revisions/R2_fig3b_distance")
    a = ap.parse_args()
    out = Path(a.out_dir)
    out.mkdir(parents=True, exist_ok=True)

    cols = yaml.safe_load(open(a.annotation))["protocol_columns"]
    with h5py.File(a.h5ad, "r") as f:
        obs = pd.DataFrame({c: np.asarray(read_elem(f["obs"][c])) for c in cols + ["experiment_number"]})
    obs["experiment_number"] = obs["experiment_number"].astype(int)
    print(f"{len(obs)} cells, {obs.experiment_number.nunique()} designs, {len(cols)} protocol parameters")

    # exactly as the notebook: sort by experiment_number, take the protocol columns, drop duplicate rows
    def vectors(df):
        return np.log1p(df.sort_values("experiment_number")[cols].drop_duplicates().values.astype(float))

    cand = obs[obs.experiment_number.isin(NEW)]
    Xc = vectors(cand)
    Xr = vectors(obs[~obs.experiment_number.isin(NEW)])
    exp_of_row = (cand.sort_values("experiment_number")[cols + ["experiment_number"]]
                  .drop_duplicates(subset=cols)["experiment_number"].values)
    print(f"candidates {Xc.shape} (designs {list(exp_of_row)}), reference {Xr.shape}")
    if list(exp_of_row) != NEW:
        raise ValueError(f"expected one unique vector per design {NEW}, got {list(exp_of_row)}")

    dose = [i for i, c in enumerate(cols) if not c.startswith(("o2", "days"))]
    lin = [i for i in range(len(cols)) if i not in dose]
    mu, sd = Xr.mean(0), Xr.std(0)
    sd[sd == 0] = 1
    mx = Xr.max(0)
    mx[mx == 0] = 1
    raw_r = np.expm1(Xr)
    lo, hi = raw_r.min(0), raw_r.max(0)
    span = np.where(hi > lo, hi - lo, 1)

    def log_max(X):
        Y = X.copy()
        Y[:, dose] = X[:, dose] / mx[dose]
        Y[:, lin] = (np.expm1(X[:, lin]) - lo[lin]) / span[lin]
        return Y

    spaces = {"log1p (published)": lambda X: X, "standardised": lambda X: (X - mu) / sd, "log_max": log_max}

    rows, rng_rows, agree, mats = [], [], [], {}
    fig, axes = plt.subplots(1, 3, figsize=(13.5, 4.2), sharex=True)
    for ax, (name, fn) in zip(axes, spaces.items()):
        C, R = fn(Xc), fn(Xr)
        D = ((C[:, None] - R[None, :]) ** 2).mean(-1)       # the notebook's metric, unchanged
        mats[name] = D
        long = pd.DataFrame({"Experiment": np.repeat(NEW, D.shape[1]), "Dist": D.ravel()})
        sns.boxplot(data=long, x="Experiment", y="Dist", order=NEW, hue="Experiment", legend=False,
                    palette=[COLORS[e] for e in NEW], linewidth=1.2, ax=ax,
                    flierprops=dict(marker="o", markerfacecolor="none", markersize=3, linewidth=0.6))
        ax.set_title(name, fontsize=11)
        ax.set_xlabel("New experiment id", fontsize=10)
        ax.set_ylabel("mean squared difference\nfrom existing recipes" if ax is axes[0] else "", fontsize=10)
        ax.spines[["top", "right"]].set_visible(False)
        med = D.mean(1) * 0 + np.median(D, axis=1)
        order = pd.Series(med, index=NEW).rank(ascending=False).astype(int)
        for e, m, q1, q3, rk in zip(NEW, med, np.percentile(D, 25, 1), np.percentile(D, 75, 1), order):
            rows.append({"space": name, "design": e, "median": m, "q1": q1, "q3": q3,
                         "rank_far_to_near": rk, "is_farthest": rk == 1})
        for k, c in enumerate(cols):
            rng_rows.append({"space": name, "reagent": c, "range_over_training": R[:, k].max() - R[:, k].min()})
    fig.suptitle("Fig. 3B under three reagent scalings (same metric: mean squared difference)", fontsize=12)
    fig.tight_layout()
    fig.savefig(out / "fig3b_distance_scalings.png", dpi=200)
    fig.savefig(out / "fig3b_distance_scalings.svg")

    per = pd.DataFrame(rows)
    per.to_csv(out / "per_design.csv", index=False)
    ref_med = per[per.space == "log1p (published)"].set_index("design")["median"]
    for name in spaces:
        m = per[per.space == name].set_index("design")["median"]
        agree.append({"space": name,
                      "spearman_medians_vs_published": spearmanr(ref_med[NEW], m[NEW])[0],
                      "spearman_all_pairs_vs_published": spearmanr(mats["log1p (published)"].ravel(),
                                                                   mats[name].ravel())[0],
                      "farthest_design": int(m.idxmax()), "nearest_design": int(m.idxmin())})
    ag = pd.DataFrame(agree)
    ag.to_csv(out / "rank_agreement.csv", index=False)
    pd.DataFrame(rng_rows).to_csv(out / "per_reagent_range.csv", index=False)

    pd.set_option("display.width", 220)
    print("\nper-design median distance and rank (1 = farthest from the training recipes):")
    print(per.pivot(index="design", columns="space", values="median").round(3).to_string())
    print(per.pivot(index="design", columns="space", values="rank_far_to_near").to_string())
    print("\nagreement with the published space:")
    print(ag.round(4).to_string(index=False))
    print("\nper-reagent range over the training designs in each space:")
    print(pd.DataFrame(rng_rows).pivot(index="reagent", columns="space",
                                       values="range_over_training").round(2).to_string())
    print("\nwritten to", out)


if __name__ == "__main__":
    main()
