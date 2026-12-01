"""Lineage-level view of the R1.1 reproducibility analysis, from saved outputs only.

Reads wells_composition.csv and pairwise_distances.csv written by
R1.1_donor_reproducibility.py, sums cell types into the six lineages used in the paper
(data_notebooks/sequential_uncertainty_reduction/loop0_to_loop1_per_ct_red.ipynb), and
  - recomputes the composition distances for the same well pairs at lineage level
  - summarises them by pair category, next to the cell-type-level values
  - recomputes between/within-run ratios with well-bootstrap intervals
  - plots per-well lineage compositions (wells sorted by run, then design; thin lines
    between designs, thick lines between runs; a strip marking pooled vs single unit)
    and lineage- vs cell-type-level distances by pair category.
No labelling or feature data is needed; light enough for a login node.
"""

import argparse
import importlib.util
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import seaborn as sns  # noqa: E402

_spec = importlib.util.spec_from_file_location(
    "repro", Path(__file__).with_name("R1.1_donor_reproducibility.py"))
repro = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(repro)

LINEAGE_MAP = {
    "HSCs": "HSC/MPP", "MPP": "HSC/MPP", "earlyMPP": "HSC/MPP",
    "CyclingPro1": "HSC/MPP", "CyclingPro2": "HSC/MPP",
    "LMPP-CLP": "B lymphoid", "MLP": "B lymphoid", "ProB": "B lymphoid", "preProB": "B lymphoid",
    "pre_cDC1": "DC", "pre_cDC2": "DC",
    "EosBasMast1": "Eos/Bas/Mast", "EosBasMast2": "Eos/Bas/Mast", "EosBasMast3": "Eos/Bas/Mast",
    "CD14Mono": "Granulocyte/Mono", "CD16Mono": "Granulocyte/Mono", "Early_GMP": "Granulocyte/Mono",
    "GMP-Neutro": "Granulocyte/Mono", "GMP_cycling": "Granulocyte/Mono",
    "EryPro": "Mgk/Ery", "MPP_MgkEry": "Mgk/Ery", "MgKEryPro1": "Mgk/Ery",
    "MgKEryPro2": "Mgk/Ery", "late_MgkPro": "Mgk/Ery",
}
LINEAGE_ORDER = ["B lymphoid", "DC", "Eos/Bas/Mast", "Granulocyte/Mono", "HSC/MPP", "Mgk/Ery"]
LINEAGE_COLORS = dict(zip(LINEAGE_ORDER, sns.color_palette("tab10", len(LINEAGE_ORDER))))
SOURCE_COLORS = {"pooled": "#8d99ae", "single unit": "#2b2d42"}
METRICS = ["aitchison", "total_variation", "jensen_shannon", "symmetric_kl", "hellinger"]


def lineage_counts(wc):
    cols = [c for c in wc.columns if c.startswith("count_") and c != "count_beads"]
    ct = wc[cols].rename(columns=lambda c: c[len("count_"):])
    unmapped = sorted(set(ct.columns) - set(LINEAGE_MAP))
    if unmapped:
        raise KeyError(f"cell types without a lineage: {unmapped}")
    return ct.T.groupby(LINEAGE_MAP).sum().T[LINEAGE_ORDER]


def plot_lineage_compositions(props, wc, groups, out):
    n, ncol = len(groups), 3
    nrow = int(np.ceil(n / ncol))
    fig, axes = plt.subplots(nrow, ncol, figsize=(5.2 * ncol, 3.4 * nrow), squeeze=False)
    for ax, (g, ds) in zip(axes.flat, groups.items()):
        w = wc[wc["experiment_number"].isin(ds)].sort_values(["experiment_id", "experiment_number", "replicate"])
        p = props.loc[w.index]
        x = np.arange(len(p))
        bottom = np.zeros(len(p))
        for lin in LINEAGE_ORDER:
            ax.bar(x, p[lin].values, bottom=bottom, color=LINEAGE_COLORS[lin], width=0.85, linewidth=0)
            bottom += p[lin].values
        des, run = w["experiment_number"].values, w["experiment_id"].values
        for b in range(1, len(w)):
            if run[b] != run[b - 1]:
                ax.axvline(b - 0.5, color="black", lw=1.6)
            elif des[b] != des[b - 1]:
                ax.axvline(b - 0.5, color="0.6", lw=0.8)
        src = np.where(w["source_id"].values == "pooled", "pooled", "single unit")
        for i, s in enumerate(src):
            ax.add_patch(plt.Rectangle((i - 0.5, -0.06), 1, 0.04, color=SOURCE_COLORS[s], clip_on=False))
        ax.set_xticks(x, des, rotation=90, fontsize=7)
        ax.set_ylim(0, 1)
        ax.set_xlim(-0.5, len(p) - 0.5)
        runs = list(dict.fromkeys(w["experiment_id"] + " (" + w["source_id"] + ")"))
        ax.set_title(f"{g}\n" + " | ".join(runs), fontsize=8)
        ax.set_ylabel("Proportion")
        ax.tick_params(axis="x", pad=8)
        sns.despine(ax=ax)
    for ax in axes.flat[n:]:
        ax.axis("off")
    handles = ([plt.Rectangle((0, 0), 1, 1, color=LINEAGE_COLORS[l]) for l in LINEAGE_ORDER]
               + [plt.Rectangle((0, 0), 1, 1, color=c) for c in SOURCE_COLORS.values()]
               + [plt.Line2D([0], [0], color="black", lw=1.6), plt.Line2D([0], [0], color="0.6", lw=0.8)])
    labels = LINEAGE_ORDER + ["Cells: pooled", "Cells: single unit", "Run boundary", "Design boundary"]
    fig.tight_layout(rect=(0, 0, 0.88, 1))
    fig.legend(handles, labels, loc="center left", bbox_to_anchor=(0.88, 0.5), frameon=False, fontsize=8)
    repro.save(fig, out, "composition_per_well_by_group_lineage")


def plot_level_comparison(long, out):
    cats = [c for c in repro.CATEGORIES if c in set(long["category"])]
    metrics = ["aitchison", "jensen_shannon", "symmetric_kl", "total_variation", "hellinger"]
    fig, axes = plt.subplots(1, len(metrics), figsize=(3.0 * len(metrics), 3.8))
    for ax, m in zip(axes, metrics):
        d = long[long["metric"] == m]
        sns.boxplot(d, x="category", y="value", hue="level", order=cats, ax=ax, showfliers=False,
                    palette={"cell type": "#7f908f", "lineage": "#005f73"}, width=0.7)
        ax.set_xticks(range(len(cats)), [repro.CAT_SHORT[repro.CATEGORIES.index(c)] for c in cats],
                      rotation=60, ha="right", fontsize=8)
        ax.set_xlabel("")
        ax.set_ylabel("")
        ax.set_title(m.replace("_", " "))
        if ax is not axes[-1]:
            ax.get_legend().remove()
        else:
            ax.legend(title="", frameon=False, fontsize=8, bbox_to_anchor=(1.02, 1), loc="upper left")
        sns.despine(ax=ax)
    fig.tight_layout()
    repro.save(fig, out, "distances_by_pair_category_lineage_vs_celltype")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--results", required=True, help="output folder of R1.1_donor_reproducibility.py")
    ap.add_argument("--pseudocount", type=float, default=0.5)
    ap.add_argument("--n-boot", type=int, default=1000)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    res = Path(a.results)
    rng = np.random.default_rng(a.seed)

    wc = pd.read_csv(res / "wells_composition.csv", index_col=0)
    pr = pd.read_csv(res / "pairwise_distances.csv")
    groups = {g: [int(x) for x in g.split(" = ")]
              for g in pd.read_csv(res / "groups.csv", index_col=0).index}

    lin = lineage_counts(wc)
    props = lin.div(lin.sum(axis=1), axis=0)

    rec = []
    for r in pr.itertuples():
        m = repro.composition_metrics(lin.loc[r.well_a].values.astype(float),
                                      lin.loc[r.well_b].values.astype(float), a.pseudocount)
        rec.append({k: m[k] for k in METRICS})
    lpr = pd.concat([pr[["group", "well_a", "well_b", "design_a", "design_b", "run_a", "run_b",
                         "source_a", "source_b", "category"]], pd.DataFrame(rec)], axis=1)

    long = pd.concat([
        lpr.melt(id_vars="category", value_vars=METRICS, var_name="metric").assign(level="lineage"),
        pr.melt(id_vars="category", value_vars=METRICS, var_name="metric").assign(level="cell type")])
    summ = (long.groupby(["level", "category", "metric"])["value"].median().unstack("metric")
            .reindex(columns=METRICS))

    ratio_rec = []
    for g, ds in groups.items():
        gw = wc[wc["experiment_number"].isin(ds)]
        if gw["experiment_id"].nunique() < 2:
            continue
        gp = lpr[lpr["group"] == g]
        for m in ["aitchison", "jensen_shannon", "symmetric_kl"]:
            def ratio(sel):
                s = gp[gp["well_a"].isin(sel) & gp["well_b"].isin(sel)]
                within = s.loc[s["category"] == repro.CATEGORIES[0], m].mean()
                return s.loc[s["run_a"] != s["run_b"], m].mean() / within if within > 0 else np.nan
            boots = []
            for _ in range(a.n_boot):
                bs = set()
                for _, dw in gw.groupby("experiment_number"):
                    bs.update(rng.choice(dw.index, len(dw), replace=True))
                boots.append(ratio(bs))
            boots = np.array(boots, dtype=float)
            ratio_rec.append({"group": g, "metric": m, "between_over_within": ratio(set(gw.index)),
                              "ci95_low": np.nanpercentile(boots, 2.5),
                              "ci95_high": np.nanpercentile(boots, 97.5),
                              "sources": " | ".join(sorted(gw["source_id"].unique()))})
    ratios = pd.DataFrame(ratio_rec)

    lin.add_prefix("count_").join(props.add_prefix("prop_")).join(
        wc[repro.WELL_META + ["group"]]).to_csv(res / "wells_composition_lineage.csv")
    lpr.to_csv(res / "pairwise_distances_lineage.csv", index=False)
    summ.to_csv(res / "summary_by_pair_category_lineage_vs_celltype.csv")
    ratios.to_csv(res / "between_within_ratios_lineage.csv", index=False)

    repro.style()
    plot_lineage_compositions(props, wc, groups, res / "figures")
    plot_level_comparison(long, res / "figures")
    print(f"done: {len(lpr)} pairs, {len(ratios)} ratio rows -> {res}")


if __name__ == "__main__":
    main()
