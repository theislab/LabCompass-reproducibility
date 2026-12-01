"""Referee comment R1.1: is the 210 vs 279 difference real, or a labelling/technical effect?

210 (run LPHO012, cord blood unit cb3) and 279 (run LPHO015, pooled) share every design
parameter, yet the classifier gives 71% vs 3% MgkPro. Three label-light checks:

  1. Marker distributions (no labels): CD41a, CD235a, CD34, CD38, CD49c (Mgk/Ery and
     maturity), CD117, CD123 (Eos/Bas/Mast), CD15, CD14, CD16 (granulocyte/monocyte), plus
     forward/side scatter, per design.
  2. Classifier probabilities instead of hard labels: mean class probability per design,
     summed per lineage; confidence (max probability); and, for cells labelled MgKEryPro1,
     how much probability they give to late_MgkPro.
  3. Technical shift between runs: the identical recipe 205 (LPHO012) = 247 (LPHO014) =
     277 (LPHO015) at 14 days. Per-marker median shifts between runs, for all cells and
     within the MPP and GMP-Neutro populations. A run-wide intensity shift in LPHO015 would
     appear here and could push cells across a fixed classifier boundary.

Designs: 210, 279 and the other 210-like recipes 239 (LPHO014) and 261 (LPHO015);
reference 205, 247, 277. Read-only on all inputs.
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
from sklearn.preprocessing import LabelEncoder

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import seaborn as sns  # noqa: E402

_here = Path(__file__).parent
_s = importlib.util.spec_from_file_location("repro", _here / "R1.1_donor_reproducibility.py")
repro = importlib.util.module_from_spec(_s)
_s.loader.exec_module(repro)
_s = importlib.util.spec_from_file_location("lab", _here / "R1.1_label_all_wells.py")
lab = importlib.util.module_from_spec(_s)
_s.loader.exec_module(lab)
_s = importlib.util.spec_from_file_location("lin", _here / "R1.1_lineage_replot.py")
lin = importlib.util.module_from_spec(_s)
_s.loader.exec_module(lin)

log = logging.getLogger("R1.1-mgk")
MGK_DESIGNS = [210, 239, 261, 279]
REF_DESIGNS = [205, 247, 277]
MARKERS = ["CD41a", "CD235a", "CD34", "CD38", "CD49c", "CD117", "CD123", "CD15", "CD14", "CD16"]
DESIGN_ORDER = MGK_DESIGNS + REF_DESIGNS
RUN_COLORS = {"LPHO012": "#780000", "LPHO014": "#005f73", "LPHO015": "#ee9b00"}


def to_probs(out):
    s = out.sum(1)
    if (out.min() >= 0) and np.allclose(s, 1, atol=1e-3):
        return out
    e = np.exp(out - out.max(1, keepdims=True))
    return e / e.sum(1, keepdims=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--adata", required=True)
    ap.add_argument("--classifier", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--cells-per-well", type=int, default=3000)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    rng = np.random.default_rng(a.seed)
    out = Path(a.out_dir)
    (out / "figures").mkdir(parents=True, exist_ok=True)

    with h5py.File(a.adata, "r") as f:
        meta = repro.read_obs_columns(f, ["experiment_number", "experiment_id", "source_id", "date", "plate",
                                          "well_id", "replicate"])
        meta["experiment_number"] = meta["experiment_number"].astype(int)
        meta = meta[meta["experiment_number"].isin(DESIGN_ORDER)].copy()
        meta["row"] = meta.index.values
        meta["well"] = (meta["experiment_number"].astype(str) + "|" + meta["experiment_id"] + "|"
                        + meta["plate"].astype(str) + "|" + meta["well_id"])
        rows = np.sort(np.concatenate([
            rng.choice(r, min(len(r), a.cells_per_well), replace=False)
            for r in meta.groupby("well")["row"].apply(np.asarray)]))
        cells = meta.set_index("row").loc[rows].reset_index()
        log.info(f"{len(cells)} cells from {cells['well'].nunique()} wells")

        var = read_elem(f["var"]).index.astype(str)
        X = repro.read_rows(f["X"], rows).astype(np.float64)
        scat_cols = repro.scatter_obs_names(f)
        S = np.stack([repro.read_rows(f["obs"][c], rows) for c in scat_cols], axis=1).astype(np.float64)

    clf = lab.load_classifier(a.classifier)
    tad = clf.train_data.adata
    ch, sc_p = tad.uns["X_channel_params"], tad.uns["X_scatter_params"]
    idx = var.get_indexer(tad.var_names.astype(str))
    classes = np.array(LabelEncoder().fit(tad.obs["cell_type"].values).classes_.tolist())
    x = np.concatenate([(X[:, idx] - ch["mean"]) / ch["std"], (S - sc_p["mean"]) / sc_p["std"]], axis=1)
    out_raw = np.concatenate([clf.predict(torch.from_numpy(x[i:i + 8192].astype(np.float32)))["cell_type"].numpy()
                              for i in range(0, len(x), 8192)])
    probs = to_probs(out_raw)
    log.info(f"classifier output was {'probabilities' if probs is out_raw else 'logits (softmax applied)'}")

    cells = pd.concat([cells, pd.DataFrame(X, columns=var), pd.DataFrame(S, columns=repro.SCATTER),
                       pd.DataFrame(probs, columns=[f"p_{c}" for c in classes])], axis=1)
    cells["label"] = classes[probs.argmax(1)]
    cells["confidence"] = probs.max(1)
    cells["lineage"] = cells["label"].map(lin.LINEAGE_MAP)
    for L in lin.LINEAGE_ORDER:
        cells[f"p_lineage_{L}"] = cells[[f"p_{c}" for c, l in lin.LINEAGE_MAP.items() if l == L]].sum(1)
    cells.to_csv(out / "cells_subsample.csv.gz", index=False)

    # 1. markers -----------------------------------------------------------------
    def top25(s):
        return s[s >= s.quantile(0.75)].mean()
    mk = cells.groupby(["experiment_number", "experiment_id"])[MARKERS + repro.SCATTER].agg(["median", top25])
    mk.columns = [f"{m}_{s}" for m, s in mk.columns]
    mk.to_csv(out / "marker_summary_per_design.csv")

    # 2. probabilities -----------------------------------------------------------
    pcols = [f"p_lineage_{L}" for L in lin.LINEAGE_ORDER]
    prob = cells.groupby("experiment_number")[pcols + ["p_late_MgkPro", "confidence"]].mean()
    hard = cells.groupby("experiment_number")["lineage"].value_counts(normalize=True).unstack().reindex(columns=lin.LINEAGE_ORDER)
    prob.join(hard.add_prefix("hard_")).to_csv(out / "probabilities_per_design.csv")
    ep1 = cells[cells["label"] == "MgKEryPro1"].groupby("experiment_number")["p_late_MgkPro"].describe()
    ep1.to_csv(out / "MgKEryPro1_cells_p_late_MgkPro.csv")

    # 3. technical shift on the identical recipe 205/247/277 ---------------------
    ref = cells[cells["experiment_number"].isin(REF_DESIGNS)]
    shift = {}
    for pop, sub in [("all cells", ref), ("MPP", ref[ref["label"] == "MPP"]),
                     ("GMP-Neutro", ref[ref["label"] == "GMP-Neutro"])]:
        med = sub.groupby("experiment_id")[list(var) + repro.SCATTER].median()
        sd = ref[list(var) + repro.SCATTER].std()
        for run in ["LPHO014", "LPHO015"]:
            if run in med.index and "LPHO012" in med.index:
                shift[(pop, f"{run} - LPHO012")] = (med.loc[run] - med.loc["LPHO012"]) / sd
        if "LPHO015" in med.index and "LPHO014" in med.index:
            shift[(pop, "LPHO015 - LPHO014")] = (med.loc["LPHO015"] - med.loc["LPHO014"]) / sd
    shift = pd.DataFrame(shift).T
    shift.to_csv(out / "technical_shift_ref_recipe_median_diff_in_sd.csv")
    n_pop = ref.groupby(["experiment_id", "label"]).size().unstack().get(["MPP", "GMP-Neutro"])
    n_pop.to_csv(out / "technical_shift_population_sizes.csv")

    # figures --------------------------------------------------------------------
    repro.style()
    cells["design"] = pd.Categorical(cells["experiment_number"].astype(str), [str(d) for d in DESIGN_ORDER])
    fig, axes = plt.subplots(2, 5, figsize=(17, 6.5), sharex=True)
    for ax, m in zip(axes.flat, MARKERS):
        sns.violinplot(cells, x="design", y=m, hue="experiment_id", palette=RUN_COLORS, ax=ax,
                       inner="quartile", cut=0, density_norm="width", linewidth=0.6, legend=ax is axes.flat[4])
        ax.axvline(3.5, color="black", lw=0.8, ls="--")
        ax.set_title(m)
        ax.set_xlabel("")
        ax.set_ylabel("")
        sns.despine(ax=ax)
    axes.flat[4].legend(title="run", frameon=False, fontsize=8, bbox_to_anchor=(1.02, 1), loc="upper left")
    fig.suptitle("210-like recipes (left of dashed line) and reference recipe 205 = 247 = 277 (right)", y=1.01, fontsize=11)
    fig.tight_layout()
    repro.save(fig, out / "figures", "markers_per_design")

    fig, axes = plt.subplots(1, 2, figsize=(11, 3.8))
    for ax, (df, title) in zip(axes, [(prob[pcols].rename(columns=lambda c: c[len("p_lineage_"):]), "Mean classifier probability"),
                                      (hard, "Hard labels (argmax)")]):
        df = df.loc[DESIGN_ORDER]
        bottom = np.zeros(len(df))
        for L in lin.LINEAGE_ORDER:
            ax.bar(df.index.astype(str), df[L].values, bottom=bottom, color=lin.LINEAGE_COLORS[L], label=L)
            bottom += df[L].values
        ax.axvline(3.5, color="black", lw=0.8, ls="--")
        ax.set_title(title)
        ax.set_ylim(0, 1)
        sns.despine(ax=ax)
    axes[1].legend(frameon=False, fontsize=8, bbox_to_anchor=(1.02, 1), loc="upper left")
    fig.tight_layout()
    repro.save(fig, out / "figures", "lineage_probabilities_vs_labels")

    fig, ax = plt.subplots(figsize=(4.5, 3.4))
    sub = cells[cells["label"] == "MgKEryPro1"]
    sns.boxplot(sub, x="design", y="p_late_MgkPro", hue="experiment_id", palette=RUN_COLORS, ax=ax,
                showfliers=False, legend=False)
    ax.set_title("Cells labelled MgKEryPro1:\nprobability of late_MgkPro")
    ax.set_xlabel("")
    sns.despine(ax=ax)
    fig.tight_layout()
    repro.save(fig, out / "figures", "MgKEryPro1_p_late_MgkPro")

    fig, ax = plt.subplots(figsize=(13, 3.2))
    sns.heatmap(shift, cmap="RdBu_r", center=0, vmin=-1, vmax=1, ax=ax,
                cbar_kws={"label": "median shift (SD units)"})
    ax.set_title("Reference recipe 205 = 247 = 277: per-marker median shift between runs")
    fig.tight_layout()
    repro.save(fig, out / "figures", "technical_shift_heatmap")

    json.dump({"args": vars(a), "n_cells": int(len(cells)), "designs": DESIGN_ORDER}, open(out / "run_info.json", "w"), indent=2)
    log.info(f"done -> {out}")


if __name__ == "__main__":
    main()
