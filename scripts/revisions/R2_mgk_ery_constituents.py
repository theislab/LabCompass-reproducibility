"""Constituent populations and phenotype distributions behind the Mgk-Ery composite endpoint.

Referee comment: designs with comparable Mgk-Ery composite abundance have matched one aggregate endpoint,
not necessarily the same cell state. This reports, for the Mgk-Ery designs (261, 262, 263) and reference
designs from the same run:

  1. the constituent populations behind the composite (late_MgkPro, EryPro and the related progenitor labels),
     per replicate well, so that designs matched on the sum can be compared on the split;
  2. the MgkPro:EryPro balance per design;
  3. marker distributions (CD41a, CD235a maturity; CD34, CD38, CD117, CD45RA, CD49c, CD90 immaturity) within
     the composite cells, and within each constituent label separately, so that differences in state are
     visible independently of the labels;
  4. an equivalence check: distance between designs against distance between replicate wells of the same
     design, in composition space and in marker space.

Reads the cumulative dataset and the classifier read-only; writes only to --out-dir.
"""

import argparse
import importlib.util
import itertools
import json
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
from sklearn.preprocessing import LabelEncoder

_spec = importlib.util.spec_from_file_location(
    "repro", Path(__file__).with_name("R1.1_donor_reproducibility.py"))
repro = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(repro)
_lab = importlib.util.spec_from_file_location(
    "labelmod", Path(__file__).with_name("R1.1_label_all_wells.py"))
labelmod = importlib.util.module_from_spec(_lab)
_lab.loader.exec_module(labelmod)

log = logging.getLogger("R2-MgkEry")
# the scored endpoint in the paper (panel H) is the broad Mgk-Ery lineage: the sum of these five labels
COMPOSITE = ["MgKEryPro1", "late_MgkPro", "EryPro", "MgKEryPro2", "MPP_MgkEry"]
RELATED = []
MATURITY = ["CD41a", "CD235a"]
IMMATURITY = ["CD34", "CD38", "CD117", "CD45RA", "CD49c", "CD90"]
TARGETS = {261: "Mgk-Ery", 263: "Mgk-Ery", 279: "Pos. control"}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--adata", required=True)
    ap.add_argument("--lab-sheet", required=True)
    ap.add_argument("--classifier", required=True)
    ap.add_argument("--designs", default="261,263,279")
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--cells-per-well", type=int, default=5000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--threads", type=int, default=int(os.environ.get("SLURM_CPUS_PER_TASK", 4)))
    a = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    torch.set_num_threads(a.threads)
    rng = np.random.default_rng(a.seed)
    out = Path(a.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    keep = {int(d) for d in a.designs.split(",")}
    markers = MATURITY + IMMATURITY

    with h5py.File(a.adata, "r") as f:
        meta = repro.read_obs_columns(f, repro.WELL_META + repro.PARAMS)
        meta["experiment_number"] = meta["experiment_number"].astype(int)
        meta = meta[meta["experiment_number"].isin(keep)]
        missing = sorted(keep - set(meta["experiment_number"].unique()))
        if missing:
            raise ValueError(f"designs not in the dataset: {missing}")
        meta["row"] = meta.index.values
        meta["well"] = (meta["experiment_number"].astype(str) + "|" + meta["experiment_id"] + "|"
                        + meta["date"] + "|" + meta["plate"].astype(str) + "|" + meta["well_id"])
        wells = meta.groupby("well")[repro.WELL_META].first()
        rows_by_well = meta.groupby("well")["row"].apply(np.asarray)
        log.info(f"{len(wells)} wells, {wells['experiment_number'].nunique()} designs")

        scatter_cols = repro.scatter_obs_names(f)
        var_names = read_elem(f["var"]).index.astype(str)
        X_ds = f["X"]
        clf = labelmod.load_classifier(a.classifier)
        tad = clf.train_data.adata
        ch, sc_p = tad.uns["X_channel_params"], tad.uns["X_scatter_params"]
        col_idx = var_names.get_indexer(tad.var_names.astype(str))
        if (col_idx < 0).any():
            raise KeyError("classifier channels missing in the dataset")
        classes = np.array(LabelEncoder().fit(tad.obs["cell_type"].values).classes_.tolist())
        m_idx = var_names.get_indexer(markers)
        if (m_idx < 0).any():
            raise KeyError(f"markers missing: {[m for m, i in zip(markers, m_idx) if i < 0]}")

        frames = []
        for i, wkey in enumerate(wells.index):
            rows = rows_by_well[wkey]
            if len(rows) > a.cells_per_well:
                rows = rng.choice(rows, a.cells_per_well, replace=False)
            rows = np.sort(rows)
            raw = repro.read_rows(X_ds, rows)
            xc = (raw[:, col_idx].astype(np.float64) - ch["mean"]) / ch["std"]
            xs = np.stack([repro.read_rows(f["obs"][c], rows) for c in scatter_cols], axis=1).astype(np.float64)
            xs = (xs - sc_p["mean"]) / sc_p["std"]
            x = np.concatenate([xc, xs], axis=1).astype(np.float32)
            preds = np.concatenate([clf.predict(torch.from_numpy(x[s:s + 8192]))["cell_type"].argmax(1).numpy()
                                    for s in range(0, len(x), 8192)])
            d = pd.DataFrame(raw[:, m_idx].astype(np.float32), columns=markers)
            d["cell_type"] = classes[preds]
            for c in ["experiment_number", "experiment_id"]:
                d[c] = wells.loc[wkey, c]
            d["well"] = wkey
            frames.append(d)
            if i % 10 == 0:
                log.info(f"  well {i + 1}/{len(wells)}")

    cells = pd.concat(frames, ignore_index=True)
    cells["experiment_number"] = cells["experiment_number"].astype(int)
    cells["target"] = cells["experiment_number"].map(TARGETS)
    cells.to_csv(out / "cells_markers.csv.gz", index=False)
    designs_sorted = sorted(keep)

    # ---- 1. constituents per well -------------------------------------------------------------
    comp = (cells.groupby(["experiment_number", "well", "cell_type"]).size().unstack(fill_value=0))
    comp = comp.div(comp.sum(axis=1), axis=0)
    for c in COMPOSITE + RELATED:
        if c not in comp.columns:
            comp[c] = 0.0
    comp["composite"] = comp[COMPOSITE].sum(axis=1)
    comp = comp.reset_index()
    comp.to_csv(out / "constituents_per_well.csv", index=False)
    per_design = comp.groupby("experiment_number")[COMPOSITE + RELATED + ["composite"]].agg(["mean", "std"])
    per_design.columns = [f"{c}_{s}" for c, s in per_design.columns]
    per_design["n_wells"] = comp.groupby("experiment_number").size()
    per_design["target"] = [TARGETS[d] for d in per_design.index]
    for lab in COMPOSITE:
        per_design[f"{lab}_share_of_lineage"] = (per_design[f"{lab}_mean"] /
                                                 per_design["composite_mean"].replace(0, np.nan))
    per_design.to_csv(out / "constituents_per_design.csv")

    # ---- 2. figure: composite total and its split ---------------------------------------------
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.2), gridspec_kw={"width_ratios": [1, 1.15]})
    ax = axes[0]
    xs_ = np.arange(len(designs_sorted))
    for k, d in enumerate(designs_sorted):
        v = comp.loc[comp.experiment_number == d, "composite"].values
        ax.bar(k, v.mean(), 0.62, color="#9ecae1" if TARGETS[d] == "Mgk-Ery" else "#d9d9d9",
               edgecolor="black", linewidth=0.6)
        ax.scatter(np.full(len(v), k) + rng.uniform(-0.13, 0.13, len(v)), v, s=14, c="black", zorder=3)
    ax.set_xticks(xs_)
    ax.set_xticklabels([f"{d}\n{TARGETS[d]}" for d in designs_sorted], fontsize=8)
    ax.set_ylabel("Mgk-Ery lineage fraction")
    ax.set_title("The aggregate endpoint that was matched", fontsize=10)

    ax = axes[1]
    bottom = np.zeros(len(designs_sorted))
    cols = {"MgKEryPro1": "#c6dbef", "late_MgkPro": "#2171b5", "EryPro": "#e6550d",
            "MgKEryPro2": "#fdae6b", "MPP_MgkEry": "#c7e9c0"}
    for lab in COMPOSITE + RELATED:
        v = np.array([comp.loc[comp.experiment_number == d, lab].mean() for d in designs_sorted])
        ax.bar(xs_, v, 0.62, bottom=bottom, color=cols[lab], edgecolor="black", linewidth=0.5, label=lab)
        bottom += v
    ax.set_xticks(xs_)
    ax.set_xticklabels([f"{d}\n{TARGETS[d]}" for d in designs_sorted], fontsize=8)
    ax.set_ylabel("Fraction of all cells")
    ax.set_title("What the composite is made of", fontsize=10)
    ax.legend(fontsize=7, frameon=False, loc="upper left", bbox_to_anchor=(1.0, 1.0))
    fig.tight_layout()
    fig.savefig(out / "constituents.png", dpi=200)
    plt.close(fig)

    # ---- 3. marker distributions within the composite cells -----------------------------------
    sub = cells[cells.cell_type.isin(COMPOSITE)]
    for scope, cc in [("lineage", sub), ("MgKEryPro1", cells[cells.cell_type == "MgKEryPro1"]),
                      ("late_MgkPro", cells[cells.cell_type == "late_MgkPro"]),
                      ("EryPro", cells[cells.cell_type == "EryPro"])]:
        present = [d for d in designs_sorted if (cc.experiment_number == d).sum() >= 50]
        if not present:
            continue
        fig, axes = plt.subplots(2, 4, figsize=(14, 6), sharex=False)
        for j, m in enumerate(markers):
            ax = axes[j // 4, j % 4]
            data = [cc.loc[cc.experiment_number == d, m].values for d in present]
            parts = ax.violinplot(data, showextrema=False, widths=0.85)
            for k, b in enumerate(parts["bodies"]):
                b.set_facecolor("#9ecae1" if TARGETS[present[k]] == "Mgk-Ery" else "#d9d9d9")
                b.set_alpha(0.9)
            ax.scatter(range(1, len(present) + 1), [np.median(v) for v in data], s=12, c="black", zorder=3)
            ax.set_xticks(range(1, len(present) + 1))
            ax.set_xticklabels(present, fontsize=7, rotation=90)
            ax.set_title(m, fontsize=9)
        for j in range(len(markers), 8):
            axes[j // 4, j % 4].axis("off")
        fig.suptitle(f"Marker intensities within {scope} cells", fontsize=11)
        fig.tight_layout()
        fig.savefig(out / f"markers_{scope}.png", dpi=200)
        plt.close(fig)

    mstats = (sub.groupby("experiment_number")[markers].median())
    mstats["n_cells"] = sub.groupby("experiment_number").size()
    mstats["target"] = [TARGETS[d] for d in mstats.index]
    mstats.to_csv(out / "marker_medians_composite.csv")

    # ---- 4. equivalence: between-design vs within-design (replicate) distance ------------------
    types = sorted(cells.cell_type.unique())
    wcomp = (cells.groupby(["experiment_number", "well", "cell_type"]).size().unstack(fill_value=0)
             .reindex(columns=types, fill_value=0))
    wcomp = wcomp.div(wcomp.sum(axis=1), axis=0)
    wmark = sub.groupby(["experiment_number", "well"])[markers].median()
    wmark = (wmark - wmark.mean()) / wmark.std(ddof=0)
    rows = []
    for name, tab, metric in [("composition (all cell types)", wcomp, "l1"),
                              ("marker state (composite cells)", wmark, "euclidean")]:
        tab = tab.dropna()
        idx = tab.index
        def dist(u, v):
            return np.abs(u - v).sum() if metric == "l1" else float(np.sqrt(((u - v) ** 2).sum()))
        within, between, between_mgk = [], [], []
        for (i1, r1), (i2, r2) in itertools.combinations(list(tab.iterrows()), 2):
            dd = dist(r1.values, r2.values)
            if i1[0] == i2[0]:
                within.append(dd)
            else:
                between.append(dd)
                if TARGETS[i1[0]] == "Mgk-Ery" and TARGETS[i2[0]] == "Mgk-Ery":
                    between_mgk.append(dd)
        rows.append({"space": name, "within_design_median": np.median(within),
                     "between_design_median": np.median(between),
                     "between_mgk_ery_designs_median": np.median(between_mgk) if between_mgk else np.nan,
                     "ratio_mgk_ery_vs_within": (np.median(between_mgk) / np.median(within))
                     if between_mgk and np.median(within) > 0 else np.nan,
                     "n_within": len(within), "n_between_mgk_ery": len(between_mgk)})
    eq = pd.DataFrame(rows)
    eq.to_csv(out / "equivalence.csv", index=False)

    json.dump({"designs": designs_sorted, "targets": {str(k): v for k, v in TARGETS.items()},
               "n_cells": int(len(cells)), "n_wells": int(len(wells)),
               "cells_per_well_cap": a.cells_per_well, "classifier": a.classifier,
               "markers": markers,
               "note": "the Mgk-Ery lineage endpoint as scored in the paper (panel H) is the sum of the five "
                       "labels in COMPOSITE; each constituent is reported separately"},
              open(out / "run_info.json", "w"), indent=2)

    pd.set_option("display.width", 250)
    print(per_design[["target", "n_wells", "composite_mean", "composite_std"]
                     + [f"{l}_mean" for l in COMPOSITE]
                     + [f"{l}_share_of_lineage" for l in COMPOSITE]].round(4).to_string())
    print()
    print(eq.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
