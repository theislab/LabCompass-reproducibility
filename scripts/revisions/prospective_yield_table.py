"""Yield table for the generated (loop) designs: recovery, absolute target-cell output and composition per input cell.

Referee request: for the prospective conditions report live-cell recovery and absolute target-cell output per input
cell, viability and full population composition, per CD34+ UCB donor (absolute yield = % purity x total cells).
This builds the table from the existing (pooled-donor) data, for every design from Loop 1 onwards; the donor
column is "pooled" until the donor-panel data exist, which can then be added with the same layout.

Per well (from wells_absolute.csv, written by absolute_counts.py):
  total cells          = cell events / bead events x beads added x 2^n   (PROVISIONAL, see README sheet)
  cells per input cell = total cells / seeded cells (counts_source_cell_phenotype)
  target cells / input = cells per input cell x target fraction (classifier labels)
Per design: mean and SD over replicate wells. Viability is not in the processed data ("not measured").
Writes <out-dir>/prospective_yield_table.xlsx and a figure. Reads only small tables.
"""

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

MULT = "absolute_number_multiplier_[2^n]"
TARGET_LABELS = {"MgkPro": ["late_MgkPro"], "EryPro": ["EryPro"], "pHSC": ["HSCs"], "Pre-ProB": ["preProB"],
                 "CD16Mono": ["CD16Mono"], "CD14Mono": ["CD14Mono"], "Mgk-Ery": ["late_MgkPro", "EryPro"]}


def target_of(cat):
    if not isinstance(cat, str):
        return ""
    for t in sorted(TARGET_LABELS, key=len, reverse=True):
        if f"{t} target" in cat or (t == "MgkPro" and "MgkPro design" in cat) or \
                (t == "CD16Mono" and "CD16Mono positive control" in cat) or \
                (t == "MgkPro" and "MgkPro positive control" in cat):
            return t
    return ""


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--wells-absolute", required=True)
    ap.add_argument("--out-dir", required=True)
    a = ap.parse_args()
    out = Path(a.out_dir)
    out.mkdir(parents=True, exist_ok=True)

    w = pd.read_csv(a.wells_absolute)
    w = w[~w.loop.astype(str).str.startswith("Screen")].copy()
    props = [c for c in w.columns if c.startswith("prop_")]
    w["donor"] = "pooled"
    w["usable"] = w.excluded.fillna("") == ""
    w["cells_per_input"] = w.total_cells / w.counts_source_cell_phenotype
    w["cells_per_input_no_2n"] = w.cells_per_input / 2.0 ** w[MULT]
    w["target"] = w["selection category"].map(target_of)
    w["target_label"] = w.target.map(lambda t: "+".join(TARGET_LABELS.get(t, [])))
    w["target_fraction"] = [w.loc[i, [f"prop_{l}" for l in TARGET_LABELS[t]]].sum() if t else np.nan
                            for i, t in zip(w.index, w.target)]
    w["target_cells_per_input"] = w.cells_per_input * w.target_fraction
    w["target_cells_per_input_no_2n"] = w.cells_per_input_no_2n * w.target_fraction
    w["viability"] = "not measured"

    u = w[w.usable]
    keys = ["donor", "experiment_id", "experiment_number"]
    info = u.groupby(keys).agg(loop=("loop", "first"), selection_category=("selection category", "first"),
                               target=("target", "first"), target_label=("target_label", "first"),
                               harvest_day=("days_of_culture_harvest", "first"), n_wells=("well", "size"))
    vals = ["total_cells", "cells_per_input", "target_fraction", "target_cells_per_input",
            "cells_per_input_no_2n", "target_cells_per_input_no_2n"]
    stats = u.groupby(keys)[vals].agg(["mean", "std"])
    stats.columns = [f"{v}_{s}" for v, s in stats.columns]
    summary = info.join(stats).reset_index()
    summary.insert(summary.columns.get_loc("target_cells_per_input_std") + 1, "viability", "not measured")
    summary = summary.rename(columns={"experiment_id": "run", "experiment_number": "design"})
    summary = summary.sort_values(["run", "design"])

    comp = u.groupby(keys)[props].mean()
    comp.columns = [c[5:] for c in comp.columns]
    comp = comp.reset_index().rename(columns={"experiment_id": "run", "experiment_number": "design"})

    well_cols = ["donor", "experiment_id", "experiment_number", "well", "plate", "well_id", "replicate", "loop",
                 "selection category", "days_of_culture_harvest", "usable", "excluded", "cell_counts",
                 "count_beads", "total_count_beads", MULT, "counts_source_cell_phenotype", "total_cells",
                 "cells_per_input", "cells_per_input_no_2n", "target", "target_label", "target_fraction",
                 "target_cells_per_input", "target_cells_per_input_no_2n", "viability"] + props
    wells = w[[c for c in well_cols if c in w.columns]].rename(
        columns={"experiment_id": "run", "experiment_number": "design"})

    readme = pd.DataFrame({"README": [
        "Yield of the generated (loop) designs per input cell: referee request on live-cell recovery, absolute",
        "target-cell output, viability and composition. All designs from Loop 1 onwards (runs LPHO012, LPHO014,",
        "LPHO015), including the base and control designs measured with them.",
        "",
        "Donor: 'pooled' = pooled cord-blood units, as in the existing runs. Donor-panel results will be added",
        "with one row per donor in the same layout.",
        "",
        "Definitions (per well; per design = mean and SD over replicate wells; unusable wells excluded):",
        "  total cells          = cell events / bead events x beads added x 2^n",
        "  cells per input cell = total cells / seeded cells (10,000 per well)  [stand-in for live-cell recovery]",
        "  target fraction      = fraction of the design's target cell type (classifier labels; Mgk-Ery = MgkPro + EryPro)",
        "  target cells / input = cells per input cell x target fraction  [= % purity x total cells / input]",
        "  composition sheet    = fractions of all cell types",
        "",
        "PROVISIONAL, to be confirmed with the lab:",
        "  - the 2^n factor (column 'absolute_number_multiplier_[2^n]') is assumed to be the number of culture",
        "    splits; columns '_no_2n' give the values without it;",
        "  - whether 'cell_counts' are live-gated events (if not, 'cells per input' is total, not live, recovery);",
        "  - viability is not in the processed data (7-AAD is in the panel; needs the raw FCS files or the lab's gating).",
        "Target cell type: from the design's selection category; empty for designs without a single target.",
    ]})

    path = out / "prospective_yield_table.xlsx"
    with pd.ExcelWriter(path) as xw:
        readme.to_excel(xw, sheet_name="README", index=False)
        summary.to_excel(xw, sheet_name="Summary", index=False)
        comp.to_excel(xw, sheet_name="Composition", index=False)
        wells.to_excel(xw, sheet_name="Wells", index=False)

    # figure: target cells per input cell, one panel per target, designs as boxes over wells
    tg = [t for t in TARGET_LABELS if (u.target == t).any()]
    fig, axes = plt.subplots(1, len(tg), figsize=(2.4 * len(tg) + 0.6, 3.8), squeeze=False)
    for j, t in enumerate(tg):
        ax = axes[0, j]
        g = u[u.target == t]
        designs = sorted(g.experiment_number.unique())
        data = [g.loc[g.experiment_number == d, "target_cells_per_input"].values for d in designs]
        ax.boxplot(data, widths=0.55, showfliers=False, medianprops={"color": "black"})
        for k, v in enumerate(data):
            ax.scatter(np.full(len(v), k + 1) + np.random.uniform(-0.12, 0.12, len(v)), v, s=10, c="#d62728",
                       zorder=3)
        ax.set_yscale("symlog", linthresh=0.01)
        ax.set_xticks(range(1, len(designs) + 1))
        ax.set_xticklabels(designs, rotation=90, fontsize=7)
        ax.set_title(t, fontsize=10)
        if j == 0:
            ax.set_ylabel("Target cells per input cell", fontsize=9)
    fig.tight_layout()
    fig.savefig(out / "target_cells_per_input.png", dpi=200)
    plt.close(fig)

    pd.set_option("display.width", 250)
    print(summary[["run", "design", "target", "n_wells", "cells_per_input_mean", "target_fraction_mean",
                   "target_cells_per_input_mean"]].round(3).to_string(index=False))
    print(f"wrote {path}")


if __name__ == "__main__":
    np.random.seed(0)
    main()
