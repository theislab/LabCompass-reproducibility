"""Single-cell marker evidence for the LY-cocktail "early B-like" designs (referee comment on DLL4 / T lineage).

The LY cocktail contains DLL4 beads, which support T-lineage differentiation, so the referee asks for the
discriminating marker combinations behind the early-B assignment. This labels the cells of the LY designs and
of comparison designs with the same classifier used in the paper, keeps the per-cell marker intensities, and
reports, without using the classifier labels for the marker read-out itself:

  1. distributions of the B-lineage (CD19, CD10) and T/NK (CD7, CD56) markers in the cells labelled preProB or
     ProB, for designs with and without the cocktail, against a marker-negative reference population;
  2. co-expression (CD19 vs CD7, CD10 vs CD7) of the same cells;
  3. per design, the share of all cells that are CD19+ (B-like) and CD7+CD19- (T-like), so that an increase of a
     T-lineage population in the cocktail designs would be visible whether or not the classifier labels it.

Positivity thresholds are data-driven, per run: the 99.5th percentile of the marker among cells labelled EryPro
or late_MgkPro (populations expected to be negative for all four markers). The panel has no T-specific markers
(no CD3, CD5, CD1a), which limits what can be excluded; this is stated in the summary.

Reads the cumulative dataset and the classifier read-only; writes only to --out-dir.
"""

import argparse
import importlib.util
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

from labcompass.models import TargetPredictionModel

_spec = importlib.util.spec_from_file_location(
    "repro", Path(__file__).with_name("R1.1_donor_reproducibility.py"))
repro = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(repro)
_lab = importlib.util.spec_from_file_location(
    "labelmod", Path(__file__).with_name("R1.1_label_all_wells.py"))
labelmod = importlib.util.module_from_spec(_lab)
_lab.loader.exec_module(labelmod)

log = logging.getLogger("R2-LY")
B_MARKERS = ["CD19", "CD10"]
T_MARKERS = ["CD7", "CD56"]
CONTEXT_MARKERS = ["CD34", "CD38", "CD45RA", "CD135", "CD117", "HLADR", "CD123", "CD45"]
B_LABELS = ["preProB", "ProB"]
NEGATIVE_REFERENCE = ["EryPro", "late_MgkPro"]
LY_COL = "ly_cocktail_[ul/well]"


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--adata", required=True)
    ap.add_argument("--lab-sheet", required=True)
    ap.add_argument("--classifier", required=True)
    ap.add_argument("--designs", required=True, help="comma-separated design numbers")
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--cells-per-well", type=int, default=5000)
    ap.add_argument("--ly-threshold", type=float, default=1.0,
                    help="ul/well from which a design counts as having the cocktail (lower non-zero = 'trace')")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--threads", type=int, default=int(os.environ.get("SLURM_CPUS_PER_TASK", 4)))
    a = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    torch.set_num_threads(a.threads)
    rng = np.random.default_rng(a.seed)
    out = Path(a.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    keep = {int(d) for d in a.designs.split(",")}

    with h5py.File(a.adata, "r") as f:
        meta = repro.read_obs_columns(f, repro.WELL_META + repro.PARAMS)
        meta["experiment_number"] = meta["experiment_number"].astype(int)
        designs = meta.groupby("experiment_number")[["experiment_id"] + repro.PARAMS].first()
        designs = repro.apply_harvest_days(designs, a.lab_sheet)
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
        markers = B_MARKERS + T_MARKERS + CONTEXT_MARKERS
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
    cells["ly_dose"] = cells["experiment_number"].map(designs[LY_COL])
    cells["group"] = np.select([cells.ly_dose >= a.ly_threshold, cells.ly_dose > 0],
                               ["with LY cocktail", "trace LY cocktail"], default="without LY cocktail")
    cells.to_csv(out / "cells_markers.csv.gz", index=False)

    # positivity thresholds: 99.5th percentile among marker-negative populations, per run
    thr = (cells[cells.cell_type.isin(NEGATIVE_REFERENCE)].groupby("experiment_id")[B_MARKERS + T_MARKERS]
           .quantile(0.995))
    thr.to_csv(out / "positivity_thresholds.csv")
    for m in B_MARKERS + T_MARKERS:
        cells[f"{m}_pos"] = cells[m].values > cells.experiment_id.map(thr[m]).values

    # 1. per design: composition of the whole culture by marker phenotype (classifier-independent)
    cells["phenotype"] = np.select(
        [cells.CD19_pos & ~cells.CD7_pos, cells.CD7_pos & ~cells.CD19_pos, cells.CD19_pos & cells.CD7_pos],
        ["CD19+CD7- (B-like)", "CD7+CD19- (T/NK-like)", "CD19+CD7+"], default="double negative")
    per_design = (cells.groupby(["experiment_id", "experiment_number", "ly_dose", "phenotype"]).size()
                  .unstack(fill_value=0))
    per_design = per_design.div(per_design.sum(axis=1), axis=0).reset_index()
    per_design.to_csv(out / "phenotype_per_design.csv", index=False)

    # 2. the cells the classifier calls early B: marker medians and positive fractions
    cells["CD19+CD10+"] = cells.CD19_pos & cells.CD10_pos
    cells["CD7+CD19-"] = cells.CD7_pos & ~cells.CD19_pos
    b = cells[cells.cell_type.isin(B_LABELS)]
    summ = b.groupby(["group", "experiment_number"]).agg(
        n_cells=("CD19", "size"),
        **{f"median_{m}": (m, "median") for m in B_MARKERS + T_MARKERS},
        **{f"frac_{m}_pos": (f"{m}_pos", "mean") for m in B_MARKERS + T_MARKERS},
        **{f"frac_{c}": (c, "mean") for c in ("CD19+CD10+", "CD7+CD19-")})
    summ.reset_index().to_csv(out / "early_B_marker_summary.csv", index=False)

    # figure 1: marker distributions of the early-B cells, with and without cocktail, vs negative reference
    ref = cells[cells.cell_type.isin(NEGATIVE_REFERENCE)]
    fig, axes = plt.subplots(1, 4, figsize=(12, 3.2))
    for ax, m in zip(axes, B_MARKERS + T_MARKERS):
        bins = np.linspace(np.percentile(cells[m], 0.1), np.percentile(cells[m], 99.9), 80)
        for sub, lab, c in ((ref, "reference (Ery/Mgk)", "0.6"),
                            (b[b.group == "without LY cocktail"], "early B, no cocktail", "#4c72b0"),
                            (b[b.group == "with LY cocktail"], "early B, LY cocktail", "#d62728")):
            if len(sub):
                ax.hist(sub[m], bins=bins, density=True, histtype="step", lw=1.6, color=c, label=lab)
        ax.axvline(float(thr[m].median()), color="black", lw=0.8, ls="--")
        ax.set_title(m + (" (B lineage)" if m in B_MARKERS else " (T/NK)"), fontsize=9)
        ax.set_xlabel("intensity", fontsize=8)
        ax.tick_params(labelsize=7)
        ax.set_yticks([])
    axes[0].set_ylabel("density", fontsize=8)
    axes[0].legend(fontsize=6, frameon=False)
    fig.suptitle("Cells labelled early B (preProB/ProB): lineage markers, dashed line = positivity threshold",
                 fontsize=10)
    fig.tight_layout()
    fig.savefig(out / "early_B_marker_distributions.png", dpi=200)
    plt.close(fig)

    # figure 2: co-expression of the early-B cells
    groups = [g for g in ("without LY cocktail", "with LY cocktail") if (b.group == g).any()]
    fig, axes = plt.subplots(2, len(groups), figsize=(3.4 * len(groups), 6.4), squeeze=False)
    for j, g in enumerate(groups):
        sub = b[b.group == g]
        for i, (mx, my) in enumerate((("CD19", "CD7"), ("CD10", "CD7"))):
            ax = axes[i, j]
            ax.hexbin(sub[mx], sub[my], gridsize=60, bins="log", cmap="Blues", mincnt=1)
            ax.axvline(float(thr[mx].median()), color="black", lw=0.8, ls="--")
            ax.axhline(float(thr[my].median()), color="black", lw=0.8, ls="--")
            ax.set_xlabel(mx, fontsize=8)
            ax.set_ylabel(my, fontsize=8)
            ax.tick_params(labelsize=7)
            if i == 0:
                ax.set_title(f"{g} (n={len(sub)})", fontsize=9)
    fig.suptitle("Cells labelled early B: B-lineage vs T/NK markers per cell", fontsize=10)
    fig.tight_layout()
    fig.savefig(out / "early_B_coexpression.png", dpi=200)
    plt.close(fig)

    # figure 3: whole-culture marker phenotypes per design (classifier-independent)
    pd_plot = per_design.sort_values(["experiment_id", "experiment_number"])
    labels = [f"{int(r.experiment_number)}\n{'LY ' + str(r.ly_dose) if r.ly_dose > 0 else 'no LY'}"
              for _, r in pd_plot.iterrows()]
    fig, ax = plt.subplots(figsize=(0.75 * len(pd_plot) + 2.5, 4.2))
    bottom = np.zeros(len(pd_plot))
    for ph, c in (("CD19+CD7- (B-like)", "#4c72b0"), ("CD19+CD7+", "#9467bd"),
                  ("CD7+CD19- (T/NK-like)", "#d62728"), ("double negative", "0.85")):
        if ph in pd_plot:
            ax.bar(range(len(pd_plot)), pd_plot[ph], bottom=bottom, label=ph, color=c)
            bottom += pd_plot[ph].values
    ax.set_xticks(range(len(pd_plot)))
    ax.set_xticklabels(labels, fontsize=7)
    ax.set_ylabel("share of all cells in the well", fontsize=9)
    ax.legend(fontsize=7, frameon=False, bbox_to_anchor=(1.01, 1), loc="upper left")
    ax.set_title("Marker phenotype of the whole culture, independent of the classifier labels", fontsize=10)
    fig.tight_layout()
    fig.savefig(out / "phenotype_per_design.png", dpi=200)
    plt.close(fig)

    info = {"designs": sorted(keep), "n_cells": int(len(cells)), "n_wells": int(len(wells)),
            "cells_per_well_cap": a.cells_per_well, "classifier": a.classifier,
            "ly_dose_per_design": designs.loc[sorted(keep), LY_COL].to_dict(),
            "threshold_rule": "99.5th percentile of the marker among EryPro/late_MgkPro cells, per run",
            "caveat": "the panel has no T-specific markers (no CD3, CD5, CD1a); CD7 is expressed by early T, NK "
                      "and some progenitors, so a T-lineage phenotype cannot be excluded by these markers alone"}
    json.dump(info, open(out / "run_info.json", "w"), indent=2, default=str)
    pd.set_option("display.width", 250)
    print(summ.round(3).to_string())
    print(per_design.round(4).to_string(index=False))
    log.info(f"done -> {out}")


if __name__ == "__main__":
    main()
