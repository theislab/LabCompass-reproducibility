"""
Paper-ready R1.1 figures (referee comment on the unit of replication).

Three figures, each in a cell-type and a lineage version:
  ladder_*          the variance ladder, trimmed to Jensen-Shannon + Aitchison
  zoom_*            205 = 247 = 277: one formulation, three runs, both source types,
                    with the well / pooled-vs-pooled / unit-vs-pooled contrasts annotated
  crosssource_*     the three groups that contain a pooled vs non-pooled contrast

Style follows the paper (CT_COLORS from general_analyisis_fig_2.ipynb, svg text kept editable).
"""
import importlib.util
from pathlib import Path
import numpy as np, pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
FULL = REPO / "project_folder/revisions/R1.1_donors/reproducibility/full"
OUT = REPO / "project_folder/revisions/R1.1_donors/figures_paper"

_s = importlib.util.spec_from_file_location("repro", HERE / "R1.1_donor_reproducibility.py")
repro = importlib.util.module_from_spec(_s); _s.loader.exec_module(repro)
_l = importlib.util.spec_from_file_location("lin", HERE / "R1.1_lineage_replot.py")
lin = importlib.util.module_from_spec(_l); _l.loader.exec_module(lin)

CAT = repro.CATEGORIES
CAT_SHORT = ["Replicate\nwells", "Same design\nsame run",
             "Diff. run\npooled\u2013pooled", "Diff. run\nunit\u2013pooled"]
ZOOM = "205 = 247 = 277"
CROSS = [ZOOM, "210 = 279", "111 = 162"]
METRICS = [("jensen_shannon", "Jensen–Shannon divergence"), ("aitchison", "Aitchison distance"),
           ("energy_distance", "Energy distance")]
ALL_METRICS = [("jensen_shannon", "Jensen\u2013Shannon"), ("aitchison", "Aitchison"),
               ("hellinger", "Hellinger"), ("total_variation", "Total variation"),
               ("symmetric_kl", "Symmetric KL"), ("kl_a_to_b", "KL(a\u2192b)"),
               ("kl_b_to_a", "KL(b\u2192a)"), ("energy_distance", "Energy distance"),
               ("mmd_rbf", "MMD (RBF)")]
LOG_METRICS = {"energy_distance", "symmetric_kl", "kl_a_to_b", "kl_b_to_a", "mmd_rbf"}


def style():
    sns.set_style("white")
    plt.rcParams.update({"font.size": 9, "axes.titlesize": 10, "axes.labelsize": 9,
                         "xtick.labelsize": 8, "ytick.labelsize": 8, "legend.fontsize": 8,
                         "svg.fonttype": "none", "figure.dpi": 150})


def save(fig, name):
    OUT.mkdir(parents=True, exist_ok=True)
    for ext in ("png", "svg"):
        fig.savefig(OUT / f"{name}.{ext}", dpi=400, bbox_inches="tight")
    plt.close(fig)
    print("wrote", name, flush=True)


# ------------------------------------------------------------------ ladder
def ladder(pairs, tag, metrics=None, ncol=None, figsize=None, logy=False):
    metrics = [m for m in (metrics or METRICS) if m[0] in pairs.columns]
    present = [c for c in CAT if c in set(pairs.category)]
    short = [CAT_SHORT[CAT.index(c)] for c in present]
    ncol = min(ncol or len(metrics), len(metrics))
    nrow = int(np.ceil(len(metrics) / ncol))
    figsize = figsize or (4.1 * ncol, 3.3 * nrow)
    fig, axes = plt.subplots(nrow, ncol, figsize=figsize)
    axes = np.atleast_1d(axes).ravel()
    for ax in axes[len(metrics):]:
        ax.set_visible(False)
    for ax, (m, lab) in zip(axes, metrics):
        if m not in pairs.columns:
            ax.set_visible(False); continue
        sns.boxplot(data=pairs, x="category", y=m, hue="category", order=present,
                    hue_order=present, palette=repro.CAT_COLORS, ax=ax, fliersize=0,
                    width=.62, linewidth=.9, legend=False)
        sns.stripplot(data=pairs, x="category", y=m, order=present, ax=ax, color="0.25",
                      size=1.6, alpha=.45, jitter=.22)
        n = pairs.groupby("category").size()
        ax.set_xticks(range(len(present)))
        ax.set_xticklabels([f"{s}\n(n={n[c]})" for s, c in zip(short, present)], fontsize=7.5)
        ax.tick_params(axis="x", pad=2)
        ax.set_xlabel(""); ax.set_ylabel(lab)
        if logy and m in LOG_METRICS:
            ax.set_yscale("log"); ax.set_ylabel(lab + " (log)")
        ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    save(fig, f"ladder_{tag}")


# ------------------------------------------------------------- stacked bars
def stacked(ax, props, classes, pal, wells, title):
    bottom = np.zeros(len(wells))
    x = np.arange(len(wells))
    for c in classes:
        v = props.loc[wells, c].values
        ax.bar(x, v, bottom=bottom, color=pal[c], width=.86, linewidth=0)
        bottom += v
    ax.set_xlim(-.6, len(wells) - .4); ax.set_ylim(0, 1)
    ax.set_title(title, fontsize=9)
    ax.set_xticks([]); ax.set_ylabel("Proportion")
    ax.spines[["top", "right"]].set_visible(False)


def group_frame(wc, group, cols):
    g = wc[wc.group == group].copy()
    g["design"] = g.experiment_number.astype(int)
    g = g.sort_values(["design", "well"])
    props = g.set_index("well")[cols]
    props.columns = [c[len("prop_"):] for c in cols]
    return g, props


def zoom(wc, pairs, classes, pal, tag):
    cols = [f"prop_{c}" for c in classes]
    g, props = group_frame(wc, ZOOM, cols)
    wells = list(props.index)
    fig, ax = plt.subplots(figsize=(7.2, 3.4))
    stacked(ax, props, classes, pal, wells, "")
    # separators + run/source labels
    bounds, labels = [], []
    for d, s in g.groupby("design", sort=True):
        i0 = wells.index(s.well.iloc[0]); i1 = wells.index(s.well.iloc[-1])
        bounds.append((i0, i1))
        src = "single unit" if s.source_id.iloc[0] != "pooled" else "pooled"
        labels.append(f"{d}\n{s.experiment_id.iloc[0]}\n({src})")
    for (i0, i1), lab in zip(bounds, labels):
        ax.text((i0 + i1) / 2, -0.055, lab, ha="center", va="top", fontsize=7.5,
                transform=ax.get_xaxis_transform())
    for (i0, _), (_, i1) in zip(bounds[1:], bounds[:-1]):
        ax.axvline((i0 + i1) / 2, color="black", lw=.9)
    # contrast brackets with median JS
    med = pairs[pairs.group == ZOOM].copy()
    med["pair"] = med.apply(lambda r: tuple(sorted([int(r.design_a), int(r.design_b)])), axis=1)
    mj = med.groupby("pair")["jensen_shannon"].median()
    def br(a, b, y, text):
        ia = (bounds[a][0] + bounds[a][1]) / 2; ib = (bounds[b][0] + bounds[b][1]) / 2
        ax.plot([ia, ia, ib, ib], [y, y + .03, y + .03, y], lw=.9, color="black",
                clip_on=False, transform=ax.get_xaxis_transform())
        ax.text((ia + ib) / 2, y + .045, text, ha="center", va="bottom", fontsize=7.5,
                transform=ax.get_xaxis_transform())
    d = sorted(g.design.unique())
    try:
        br(1, 2, 1.02, f"Pooled vs pooled\nJS = {mj[(d[1], d[2])]:.3f}")
        br(0, 2, 1.20, f"Single unit vs pooled\nJS = {mj[(d[0], d[2])]:.3f}")
    except KeyError as e:
        print("bracket skipped:", e, flush=True)
    handles = [plt.Rectangle((0, 0), 1, 1, color=pal[c]) for c in classes]
    ax.legend(handles, classes, bbox_to_anchor=(1.01, 1), loc="upper left",
              frameon=False, ncol=1 if len(classes) < 8 else 2)
    fig.tight_layout()
    save(fig, f"zoom_205_247_277_{tag}")


def crosssource(wc, classes, pal, tag):
    cols = [f"prop_{c}" for c in classes]
    avail = [gp for gp in CROSS if (wc.group == gp).any()]
    fig, axes = plt.subplots(1, len(avail), figsize=(3.1 * len(avail), 3.2))
    axes = np.atleast_1d(axes)
    for ax, gp in zip(axes, avail):
        g, props = group_frame(wc, gp, cols)
        wells = list(props.index)
        srcs = " | ".join(f"{int(d)}: {s.source_id.iloc[0]}" for d, s in g.groupby("design"))
        stacked(ax, props, classes, pal, wells, f"{gp}\n{srcs}")
        prev = None
        for d, s in g.groupby("design", sort=True):
            i0 = wells.index(s.well.iloc[0])
            if prev is not None:
                ax.axvline(i0 - .5, color="black", lw=.9)
            prev = d
        if ax is not axes[0]:
            ax.set_ylabel("")
    handles = [plt.Rectangle((0, 0), 1, 1, color=pal[c]) for c in classes]
    axes[-1].legend(handles, classes, bbox_to_anchor=(1.01, 1), loc="upper left",
                    frameon=False, ncol=1 if len(classes) < 8 else 2)
    fig.tight_layout()
    save(fig, f"crosssource_{tag}")



# ------------------------------------------- metrics for the zoom group alone
ZCATS = ["Wells\n(single unit)", "Wells\n(pooled)",
         "Diff. run\npooled\u2013pooled", "Diff. run\nunit\u2013pooled"]
ZCOLORS = dict(zip(ZCATS, ["#0a6c78", "#005f73", "#ae2012", "#780000"]))


def zoom_categories(pairs, group=ZOOM, unit_design=205):
    """Relabel the pairs of one group into the four contrasts of interest."""
    g = pairs[pairs.group == group].copy()
    a = g.design_a.astype(int); b = g.design_b.astype(int)
    same = a == b
    has_unit = (a == unit_design) | (b == unit_design)
    cat = pd.Series(index=g.index, dtype=object)
    cat[same & has_unit] = ZCATS[0]
    cat[same & ~has_unit] = ZCATS[1]
    cat[~same & ~has_unit] = ZCATS[2]
    cat[~same & has_unit] = ZCATS[3]
    g["zcat"] = cat
    return g.dropna(subset=["zcat"])


def zoom_ladder(pairs, tag, metrics, ncol, figsize, logy=True):
    g = zoom_categories(pairs)
    metrics = [m for m in metrics if m[0] in g.columns]
    present = [c for c in ZCATS if c in set(g.zcat)]
    ncol = min(ncol, len(metrics))
    nrow = int(np.ceil(len(metrics) / ncol))
    fig, axes = plt.subplots(nrow, ncol, figsize=(4.1 * ncol, 3.4 * nrow))
    axes = np.atleast_1d(axes).ravel()
    for ax in axes[len(metrics):]:
        ax.set_visible(False)
    n = g.groupby("zcat").size()
    for ax, (m, lab) in zip(axes, metrics):
        if m not in g.columns:
            ax.set_visible(False); continue
        sns.boxplot(data=g, x="zcat", y=m, hue="zcat", order=present, hue_order=present,
                    palette=ZCOLORS, ax=ax, fliersize=0, width=.62, linewidth=.9, legend=False)
        sns.stripplot(data=g, x="zcat", y=m, order=present, ax=ax, color="0.25",
                      size=2.4, alpha=.55, jitter=.22)
        ax.set_xticks(range(len(present)))
        ax.set_xticklabels([f"{c}\n(n={n[c]})" for c in present], fontsize=7)
        ax.tick_params(axis="x", pad=2)
        ax.set_xlabel(""); ax.set_ylabel(lab)
        if logy and m in LOG_METRICS:
            ax.set_yscale("log"); ax.set_ylabel(lab + " (log)")
        ax.spines[["top", "right"]].set_visible(False)
    fig.suptitle("205 = 247 = 277  (one formulation, three runs)", fontsize=10, y=1.005)
    fig.tight_layout()
    save(fig, f"zoomladder_{tag}")


def main():
    style()
    # ---- cell type
    wc = pd.read_csv(FULL / "wells_composition.csv")
    pairs = pd.read_csv(FULL / "pairwise_distances.csv")
    classes = [c[len("prop_"):] for c in wc.columns if c.startswith("prop_")]
    pal = repro.ct_palette(classes)
    ladder(pairs, "celltype", logy=True)
    ladder(pairs, "ALLMETRICS_celltype", metrics=ALL_METRICS, ncol=3,
           figsize=(12.6, 10.2), logy=True)
    zoom(wc, pairs, classes, pal, "celltype")
    zoom_ladder(pairs, "celltype", METRICS, 3, (12.0, 3.5))
    zoom_ladder(pairs, "ALLMETRICS_celltype", ALL_METRICS, 3, (12.6, 10.2))
    crosssource(wc, classes, pal, "celltype")

    # ---- lineage
    wl = pd.read_csv(FULL / "wells_composition_lineage.csv")
    pl = pd.read_csv(FULL / "pairwise_distances_lineage.csv")
    lclasses = [c for c in lin.LINEAGE_ORDER if f"prop_{c}" in wl.columns]
    paper_lineage = {"HSC/MPP": repro.CT_COLORS["HSCs"],
                     "Mgk/Ery": repro.CT_COLORS["MgkPro"],
                     "Granulocyte/Mono": repro.CT_COLORS["GMP-Neutro"],
                     "Eos/Bas/Mast": repro.CT_COLORS["EosBasMast1"],
                     "B lymphoid": repro.CT_COLORS["preProB"],
                     "DC": repro.CT_COLORS["Pre-DC1"]}
    lpal = {c: paper_lineage[c] for c in lclasses}
    ladder(pl, "lineage", logy=True)
    ladder(pl, "ALLMETRICS_lineage", metrics=ALL_METRICS, ncol=3,
           figsize=(12.6, 10.2), logy=True)
    zoom(wl, pl, lclasses, lpal, "lineage")
    zoom_ladder(pl, "lineage", METRICS, 3, (12.0, 3.5))
    zoom_ladder(pl, "ALLMETRICS_lineage", ALL_METRICS, 3, (12.6, 10.2))
    crosssource(wl, lclasses, lpal, "lineage")
    print("\nwrote to", OUT, flush=True)


if __name__ == "__main__":
    main()
