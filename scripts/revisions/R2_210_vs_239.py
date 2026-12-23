"""Referee comment on lines 319-322: is design 239 a noisy copy of design 210 with lower performance?

The referee compares 210 (70% MgkPro, training design) with the best generated design 239 (reported 44%) and
reads 239 as a recapitulation of 210 with noise. The two were measured in different runs, so this assembles
everything needed to judge that comparison:

  1. per-well composition and bead-based absolute numbers for 210, 239 and their same-run context
     (205 in LPHO012; 240 and the comparator 247 in LPHO014) plus 279, which is the 210 recipe repeated in
     LPHO015 - the direct measure of how reproducible 210's 70% is;
  2. the Mgk-Ery lineage, not only late_MgkPro: MPP_MgkEry, MgKEryPro1, MgKEryPro2, late_MgkPro, EryPro, with
     the share of the lineage that is late (mature) in each design, to test whether 210 and 239 differ in
     maturity rather than in lineage output;
  3. total cells per well and absolute target cells per well, to separate "higher fraction" from "more cells";
  4. the recipes themselves: parameter-by-parameter difference between 210 and 239, their distance in the
     Fig. 3B metric (mean squared difference of log1p) and in the range-normalised log_max space, and where
     that distance sits in the distribution of distances among training designs;
  5. marker distributions of the classifier-labelled late_MgkPro cells of each design (CD41a, CD34, CD117,
     CD235a, CD45), to compare the cells themselves and not only their counts.

Items 1-4 read the absolute-counts well table and the design parameters; item 5 reads the cumulative dataset
and labels cells with the same classifier as the other R1.1/R2 analyses. Everything is read-only; outputs go
to --out-dir.
"""
import argparse
import importlib.util
import logging
import os
from pathlib import Path

import h5py
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from anndata.io import read_elem
from scipy.spatial.distance import pdist, squareform
from sklearn.preprocessing import LabelEncoder

REPO = Path(__file__).resolve().parents[2]
PF = REPO / "project_folder"
_s = importlib.util.spec_from_file_location("repro", REPO / "scripts/revisions/R1.1_donor_reproducibility.py")
repro = importlib.util.module_from_spec(_s); _s.loader.exec_module(repro)
_l = importlib.util.spec_from_file_location("labelmod", REPO / "scripts/revisions/R1.1_label_all_wells.py")
labelmod = importlib.util.module_from_spec(_l); _l.loader.exec_module(labelmod)
_d = importlib.util.spec_from_file_location("dd", REPO / "scripts/revisions/R1.2v_design_distances.py")
dd = importlib.util.module_from_spec(_d); _d.loader.exec_module(dd)

log = logging.getLogger("R2-210v239")
LINEAGE = ["MPP_MgkEry", "MgKEryPro1", "MgKEryPro2", "late_MgkPro", "EryPro"]
MATURE = "late_MgkPro"
MARKERS = ["CD41a", "CD34", "CD117", "CD235a", "CD45", "CD49c", "CD38"]
# design -> role, in the order the panels use
ROLE = {210: "210 (training, LPHO012)", 205: "205 (same-run base, LPHO012)",
        239: "239 (generated, LPHO014)", 240: "240 (generated, LPHO014)",
        247: "247 (= 205 repeat, same-run comparator, LPHO014)", 279: "279 (= 210 recipe, LPHO015)"}
COL = {210: "#264653", 205: "#8ecae6", 239: "#c1121f", 240: "#e76f51", 247: "#adb5bd", 279: "#6a4c93"}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--wells-absolute", default=PF / "revisions/absolute_counts/no_multiplier/wells_absolute.csv")
    ap.add_argument("--designs-csv", default=PF / "revisions/R1.1_donors/panel_candidates/all_wells/designs_parameters.csv")
    ap.add_argument("--stage-designs", default=PF / "revisions/R1.2_v_fixed_config/data/checks/stage_designs.csv")
    ap.add_argument("--adata", default=PF / "output/loops/data/loop5/adata_full.h5ad")
    ap.add_argument("--classifier", default=PF / "output/checkpoints/cell_type_classifier/2026-04-08_00-00-38/easy-monkey-341_TargetPredictionModel.pkl")
    ap.add_argument("--lab-sheet", default=PF / "data/gdrive/LPHO015/LPHO015/LPHO015_cheatsheet_sample_info 1.xlsx")
    ap.add_argument("--out-dir", default=PF / "revisions/R2_210_vs_239")
    ap.add_argument("--cells-per-well", type=int, default=5000)
    ap.add_argument("--skip-markers", action="store_true")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    out = Path(a.out_dir); out.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(a.seed)
    keep = list(ROLE)

    # ---------- 1-3: wells, composition, absolute numbers ----------
    w = pd.read_csv(a.wells_absolute)
    w = w[w.experiment_number.isin(keep)].copy()
    missing = sorted(set(keep) - set(w.experiment_number))
    if missing:
        raise ValueError(f"designs absent from {a.wells_absolute}: {missing}")
    w["lineage_prop"] = w[[f"prop_{c}" for c in LINEAGE]].sum(1)
    w["mature_share_of_lineage"] = w[f"prop_{MATURE}"] / w["lineage_prop"].replace(0, np.nan)
    w["abs_lineage"] = w[[f"abs_{c}" for c in LINEAGE]].sum(1)
    cols = (["well", "experiment_number", "experiment_id", "source_id", "date", "replicate",
             "days_of_culture_harvest", "total_cells", "lineage_prop", "mature_share_of_lineage", "abs_lineage"]
            + [f"prop_{c}" for c in LINEAGE] + [f"abs_{c}" for c in LINEAGE])
    w[cols].to_csv(out / "well_level.csv", index=False)

    agg = {"n_wells": ("well", "size"), "run": ("experiment_id", "first"), "donor": ("source_id", "first"),
           "harvest_day": ("days_of_culture_harvest", "first"),
           "total_cells_mean": ("total_cells", "mean"), "total_cells_sd": ("total_cells", "std"),
           "prop_MgkPro_mean": (f"prop_{MATURE}", "mean"), "prop_MgkPro_sd": (f"prop_{MATURE}", "std"),
           "prop_MgkPro_min": (f"prop_{MATURE}", "min"), "prop_MgkPro_max": (f"prop_{MATURE}", "max"),
           "abs_MgkPro_mean": (f"abs_{MATURE}", "mean"), "abs_MgkPro_sd": (f"abs_{MATURE}", "std"),
           "lineage_prop_mean": ("lineage_prop", "mean"), "lineage_prop_sd": ("lineage_prop", "std"),
           "abs_lineage_mean": ("abs_lineage", "mean"),
           "mature_share_mean": ("mature_share_of_lineage", "mean")}
    s = w.groupby("experiment_number").agg(**agg)
    s["role"] = [ROLE[i] for i in s.index]
    s["cv_prop_MgkPro_within_run"] = s.prop_MgkPro_sd / s.prop_MgkPro_mean
    for c in LINEAGE:
        s[f"prop_{c}"] = w.groupby("experiment_number")[f"prop_{c}"].mean()
    s.to_csv(out / "design_summary.csv")
    log.info("\n" + s[["role", "n_wells", "total_cells_mean", "prop_MgkPro_mean", "prop_MgkPro_min",
                       "prop_MgkPro_max", "abs_MgkPro_mean", "lineage_prop_mean",
                       "mature_share_mean"]].round(4).to_string())

    # ---------- 4: the recipes ----------
    des = pd.read_csv(a.designs_csv).set_index("experiment_number").sort_index()
    P = des[dd.PARAMS].astype(float)
    rec = pd.DataFrame({"210": P.loc[210], "239": P.loc[239]})
    rec["identical"] = np.isclose(rec["210"], rec["239"])
    rec["ratio_239_over_210"] = rec["239"] / rec["210"].replace(0, np.nan)
    rec["abs_log1p_difference"] = (np.log1p(rec["239"]) - np.log1p(rec["210"])).abs()
    rec.sort_values("abs_log1p_difference", ascending=False).to_csv(out / "recipe_210_vs_239.csv")
    log.info("\n" + rec.sort_values("abs_log1p_difference", ascending=False).round(3).to_string())

    L = np.log1p(P)
    F = dd.normalizations(P)["log_max"]
    st = pd.read_csv(a.stage_designs)
    train = st.loc[st["D1"].notna() & (st["D1"] > 0), "design"].astype(int).tolist()   # Loop 1 training pool
    train = [d for d in train if d in P.index]
    fig3b = lambda i, j: float(((L.loc[i] - L.loc[j]) ** 2).mean())
    Dtr = squareform(pdist(L.loc[train].values))
    pairs = Dtr[np.triu_indices(len(train), 1)] ** 2 / L.shape[1]
    Dlm = pd.DataFrame(squareform(pdist(F.values)), index=P.index, columns=P.index)
    dist = {"fig3b_metric_210_vs_239": fig3b(210, 239),
            "fig3b_percentile_among_training_pairs": float(100 * (pairs < fig3b(210, 239)).mean()),
            "fig3b_median_training_pair": float(np.median(pairs)),
            "log_max_210_vs_239": float(Dlm.loc[210, 239]),
            "log_max_nearest_training_to_239": float(Dlm.loc[239, [d for d in train if d != 239]].min()),
            "nearest_training_design_to_239": int(Dlm.loc[239, [d for d in train if d != 239]].idxmin()),
            "n_parameters_identical": int(rec.identical.sum()), "n_parameters": int(len(rec))}
    pd.Series(dist).to_csv(out / "distance_210_vs_239.csv")
    log.info("\n" + pd.Series(dist).to_string())

    # ---------- 5: markers of the labelled MgkPro cells ----------
    cells = None
    if not a.skip_markers:
        with h5py.File(a.adata, "r") as f:
            meta = repro.read_obs_columns(f, repro.WELL_META)
            meta["experiment_number"] = meta["experiment_number"].astype(int)
            meta = meta[meta.experiment_number.isin(keep)]
            meta["row"] = meta.index.values
            meta["well"] = (meta.experiment_number.astype(str) + "|" + meta.experiment_id + "|" + meta.date
                            + "|" + meta.plate.astype(str) + "|" + meta.well_id)
            wells = meta.groupby("well")[repro.WELL_META].first()
            rows_by_well = meta.groupby("well")["row"].apply(np.asarray)
            log.info(f"{len(wells)} wells for marker read-out")
            scatter_cols = repro.scatter_obs_names(f)
            var_names = read_elem(f["var"]).index.astype(str)
            clf = labelmod.load_classifier(str(a.classifier))
            tad = clf.train_data.adata
            ch, sc_p = tad.uns["X_channel_params"], tad.uns["X_scatter_params"]
            cidx = var_names.get_indexer(tad.var_names.astype(str))
            classes = np.array(LabelEncoder().fit(tad.obs["cell_type"].values).classes_.tolist())
            midx = var_names.get_indexer(MARKERS)
            if (midx < 0).any():
                raise KeyError(f"markers missing: {[m for m, i in zip(MARKERS, midx) if i < 0]}")
            frames = []
            for i, wk in enumerate(wells.index):
                rows = rows_by_well[wk]
                if len(rows) > a.cells_per_well:
                    rows = rng.choice(rows, a.cells_per_well, replace=False)
                rows = np.sort(rows)
                raw = repro.read_rows(f["X"], rows)
                xc = (raw[:, cidx].astype(np.float64) - ch["mean"]) / ch["std"]
                xs = np.stack([repro.read_rows(f["obs"][c], rows) for c in scatter_cols], 1).astype(np.float64)
                xs = (xs - sc_p["mean"]) / sc_p["std"]
                x = np.concatenate([xc, xs], 1).astype(np.float32)
                pr = np.concatenate([clf.predict(torch.from_numpy(x[s:s + 8192]))["cell_type"].argmax(1).numpy()
                                     for s in range(0, len(x), 8192)])
                d = pd.DataFrame(raw[:, midx].astype(np.float32), columns=MARKERS)
                d["cell_type"] = classes[pr]
                d["experiment_number"] = int(wells.loc[wk, "experiment_number"])
                d["well"] = wk
                frames.append(d)
                log.info(f"  well {i + 1}/{len(wells)} ({wk})")
        cells = pd.concat(frames, ignore_index=True)
        cells.to_csv(out / "cells_markers.csv.gz", index=False)
        mg = cells[cells.cell_type == MATURE]
        q = (mg.groupby("experiment_number")[MARKERS].describe(percentiles=[.25, .5, .75]))
        q.to_csv(out / "mgkpro_marker_quantiles.csv")
        log.info("\nmedian marker value in labelled late_MgkPro cells:\n"
                 + mg.groupby("experiment_number")[MARKERS].median().round(3).to_string())

    # ---------- figure ----------
    order = [210, 205, 239, 240, 247, 279]
    order = [d for d in order if d in set(w.experiment_number)]
    n = 4 if cells is None else 5
    fig, axes = plt.subplots(1, n, figsize=(4.1 * n, 4.4))
    xs = np.arange(len(order))

    def strip(ax, col, title, ylab, log_y=False):
        for x, d in zip(xs, order):
            v = w.loc[w.experiment_number == d, col].values
            ax.scatter(np.full(len(v), x) + rng.uniform(-.09, .09, len(v)), v, s=34, color=COL[d],
                       edgecolor="k", lw=.4, zorder=3)
            ax.hlines(np.median(v), x - .25, x + .25, color=COL[d], lw=2.5, zorder=2)
        ax.set_xticks(xs); ax.set_xticklabels(order)
        ax.set_title(title, fontsize=10); ax.set_ylabel(ylab, fontsize=9)
        ax.set_xlabel("design", fontsize=9)
        if log_y:
            ax.set_yscale("log")
        ax.spines[["top", "right"]].set_visible(False)

    strip(axes[0], f"prop_{MATURE}", "A  MgkPro fraction per well", "fraction of cells")
    strip(axes[1], "total_cells", "B  total cells per well (beads)", "cells per well", log_y=True)
    strip(axes[2], f"abs_{MATURE}", "C  absolute MgkPro per well", "MgkPro cells per well", log_y=True)
    b = w.groupby("experiment_number")[[f"prop_{c}" for c in LINEAGE]].mean().loc[order]
    bottom = np.zeros(len(order))
    for c, cl in zip(LINEAGE, ["#e9d8a6", "#94d2bd", "#0a9396", "#264653", "#ae2012"]):
        axes[3].bar(xs, b[f"prop_{c}"], .62, bottom=bottom, label=c, color=cl, edgecolor="w", lw=.5)
        bottom += b[f"prop_{c}"].values
    axes[3].set_xticks(xs); axes[3].set_xticklabels(order)
    axes[3].set_title("D  Mgk-Ery lineage composition", fontsize=10)
    axes[3].set_ylabel("mean fraction of cells", fontsize=9); axes[3].set_xlabel("design", fontsize=9)
    axes[3].legend(fontsize=7, frameon=False)
    axes[3].spines[["top", "right"]].set_visible(False)
    if cells is not None:
        mg = cells[(cells.cell_type == MATURE) & (cells.experiment_number.isin([210, 239]))]
        for d in [210, 239]:
            v = mg.loc[mg.experiment_number == d, "CD41a"].values
            axes[4].hist(v, bins=60, density=True, histtype="step", lw=2, color=COL[d], label=str(d))
        axes[4].set_title("E  CD41a in labelled MgkPro cells", fontsize=10)
        axes[4].set_xlabel("CD41a", fontsize=9); axes[4].set_ylabel("density", fontsize=9)
        axes[4].legend(fontsize=8, frameon=False)
        axes[4].spines[["top", "right"]].set_visible(False)
    fig.suptitle("Design 210 (training) against design 239 (generated), with same-run context", fontsize=12)
    fig.tight_layout()
    fig.savefig(out / "210_vs_239.png", dpi=200)
    fig.savefig(out / "210_vs_239.svg")
    log.info(f"written to {out}")


if __name__ == "__main__":
    main()
