"""Fig. 4E: which unhighlighted designs are the high-marker columns, and why is the per-cell spread so wide?

Referee comment on Fig. 4E: (i) have the authors looked into the other high-expression designs that are not
highlighted - in the CD41a panel a neighbouring column looks higher than the generated designs, and it is
probably a training design, which should then be coloured differently; is one of the high CD235a columns
design 1178? (ii) why does the marker expression span zero to maximum within a design?

Fig. 4E is cells 43-44 of data_notebooks/loop2/data_analysis/experimental_results_analysis.ipynb: a per-cell
stripplot of CD41a (resp. CD235a) over experiment_number, Loop 1 (adata_500k) concatenated with the annotated
Loop 2 and Loop 2.5 data, the other target's designs dropped, x tick labels suppressed and everything but the
three generated designs in grey. experiment_number is cast to str before being made categorical, so the x
order is a lexicographic sort of the design numbers - which is how the columns are identified again here.

This script
  * reproduces that x order and reports, per design, the mean / median / 90th percentile of the marker and
    the fraction of marker-positive cells, with loop, run and whether the design is a screen design, a
    Loop 1 measured design, generated or a control, so every column in the published panel can be named;
  * answers (ii) by splitting the per-cell marker distribution by annotated cell type and, across designs,
    correlating the fraction of marker-positive cells with the fraction of the corresponding cell type: if
    the within-design spread is a cell-type mixture rather than measurement noise, that correlation is tight
    and the per-cell distribution is bimodal within every design;
  * redraws both panels with the generated designs, the known positive reference designs (210 for CD41a,
    1178 for CD235a) and the rest in three colours, with the highest columns labelled.

The redraw deliberately shows any training design that beats the generated ones rather than hiding it; that
is the point of the referee's question. Read-only; writes only to --out-dir.
"""
import argparse
import logging
from pathlib import Path

import anndata as ad
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import scanpy as sc
from scipy.stats import pearsonr, spearmanr

REPO = Path(__file__).resolve().parents[2]
PF = REPO / "project_folder"
log = logging.getLogger("R2-fig4e")

# panel -> (marker, designs highlighted in the paper, designs dropped by the notebook, positive reference,
#           cell types the marker reports on, percentile the notebook used for a positivity gate)
PANELS = {
    "CD41a": dict(marker="CD41a", highlight=["239", "240", "248"],
                  exclude=["241", "242", "243", "244", "245", "246", "247", "249", "250", "251", "252"],
                  reference=["210"], types=["MgKEryPro2", "late_MgkPro"], pct=87,
                  title="MgkPro-enriching designs"),
    "CD235a": dict(marker="CD235a", highlight=["241", "242", "249"],
                   exclude=["239", "240", "243", "244", "245", "246", "247", "248", "250", "251"],
                   reference=["1178", "1100", "1099"], types=["EryPro"], pct=80,
                   title="EryPro-enriching designs"),
}
COL = {"generated": "#780000", "reference": "#0a9396", "other": "#9a9a9a"}


def category_of(design, acc):
    if design not in acc.index:
        return "not in the accounting table"
    c = str(acc.loc[design, "selection category"])
    return ("generated" if "Generated" in c else "control" if c.startswith("Control") else
            "Loop 1 measured" if "Held-out measured" in c else
            "screen design" if "Screen design" in c else c)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--loop1", default=PF / "output/loops/data/loop1/adata_500k.h5ad")
    ap.add_argument("--loop2", default=PF / "derived/annotated/loop2_annotated.h5ad")
    ap.add_argument("--loop2p5", default=PF / "derived/annotated/loop2p5_annotated.h5ad")
    ap.add_argument("--accounting", default=PF / "revisions/loop_accounting/loop_accounting.xlsx")
    ap.add_argument("--out-dir", default=PF / "revisions/R2_fig4e")
    ap.add_argument("--equal-cells", type=int, default=0,
                    help="subsample every design to this many cells before plotting and ranking, so that "
                         "columns with more cells do not look denser or reach further into the tail; "
                         "0 keeps every cell, as the published panel does")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    out = Path(a.out_dir); out.mkdir(parents=True, exist_ok=True)

    log.info("reading the three objects the notebook concatenates")
    parts = [sc.read_h5ad(a.loop1), sc.read_h5ad(a.loop2), sc.read_h5ad(a.loop2p5)]
    for p, n in zip(parts, ["loop1", "loop2", "loop2p5"]):
        log.info(f"  {n}: {p.shape[0]} cells, {p.obs.experiment_number.nunique()} designs")
    adata = ad.concat(parts, label="source", keys=["loop1", "loop2", "loop2p5"])
    adata.obs["experiment_number"] = adata.obs["experiment_number"].astype(str)
    log.info(f"combined: {adata.shape[0]} cells, {adata.obs.experiment_number.nunique()} designs")

    acc = pd.read_excel(a.accounting, sheet_name="All designs").set_index("design")
    obs = adata.obs[["experiment_number", "cell_type", "experiment_id", "source"]].copy()
    for m in ["CD41a", "CD235a"]:
        X = adata[:, m].X
        obs[m] = np.asarray(X.todense()).ravel() if hasattr(X, "todense") else np.asarray(X).ravel()

    if a.equal_cells:
        n0 = len(obs)
        obs = (obs.groupby("experiment_number", observed=True, group_keys=False)
                  .apply(lambda d: d.sample(min(len(d), a.equal_cells), random_state=a.seed)))
        log.info(f"subsampled every design to at most {a.equal_cells} cells: {n0} -> {len(obs)} cells; "
                 f"per-design counts now {obs.experiment_number.value_counts().min()}"
                 f"-{obs.experiment_number.value_counts().max()}")

    summaries = {}
    for name, cfg in PANELS.items():
        m = cfg["marker"]
        df = obs[~obs.experiment_number.isin(cfg["exclude"])].copy()
        order = sorted(df.experiment_number.unique())          # the notebook's lexicographic category order
        gate = float(np.percentile(df[m], cfg["pct"]))
        df["positive"] = df[m] > gate
        df["is_target_type"] = df.cell_type.astype(str).isin(cfg["types"])
        g = df.groupby("experiment_number", observed=True)
        gt = df[df.is_target_type].groupby("experiment_number", observed=True)      # annotated target cells
        gp = df[df.positive].groupby("experiment_number", observed=True)            # cells above the gate
        t = pd.DataFrame({
            "x_position": [order.index(d) for d in g.size().index],
            "n_cells": g.size(), "mean": g[m].mean(), "median": g[m].median(),
            "p90": g[m].quantile(.90), "p99": g[m].quantile(.99), "max": g[m].max(),
            "frac_positive": g.positive.mean(), "frac_target_type": g.is_target_type.mean(),
            # how bright the marker-carrying cells are, which is separate from how many there are
            "n_target_cells": gt.size(), "target_median": gt[m].median(), "target_p90": gt[m].quantile(.90),
            "n_positive_cells": gp.size(), "positive_median": gp[m].median(),
            "positive_p90": gp[m].quantile(.90),
            "run": g.experiment_id.first(), "source": g["source"].first(),
        })
        t.index = t.index.astype(int)
        t["category"] = [category_of(d, acc) for d in t.index]
        t["loop"] = [acc.loc[d, "loop"] if d in acc.index else "" for d in t.index]
        t["role"] = np.where([str(d) in cfg["highlight"] for d in t.index], "generated (highlighted)",
                    np.where([str(d) in cfg["reference"] for d in t.index], "positive reference", "other"))
        t[["n_target_cells", "n_positive_cells"]] = t[["n_target_cells", "n_positive_cells"]].fillna(0)
        t = t.sort_values("p90", ascending=False)
        t.to_csv(out / f"{name}_per_design.csv")
        summaries[name] = (t, df, gate, order, cfg)

        log.info(f"\n===== {name} (gate = {cfg['pct']}th percentile = {gate:.3f}) =====")
        log.info("top 12 designs by the 90th percentile of per-cell expression:\n"
                 + t.head(12)[["x_position", "n_cells", "mean", "p90", "frac_positive",
                               "frac_target_type", "run", "category", "role"]].round(4).to_string())
        hl = [int(x) for x in cfg["highlight"]]
        # abundance (how many cells carry the marker) and intensity (how bright those cells are) are
        # different questions: the referee's panel is read as intensity, the ranking above is abundance.
        enough = t[t.n_target_cells >= 50].sort_values("target_median", ascending=False)
        log.info(f"\nintensity: {m} among annotated {cfg['types']} cells, designs with >= 50 such cells "
                 f"({len(enough)} of {len(t)}), top 12:\n"
                 + enough.head(12)[["n_target_cells", "target_median", "target_p90", "frac_target_type",
                                    "run", "category", "role"]].round(4).to_string())
        for d in [int(x) for x in cfg["highlight"] + cfg["reference"]]:
            if d in enough.index:
                log.info(f"  design {d}: intensity rank {list(enough.index).index(d) + 1} of {len(enough)} "
                         f"(median {enough.loc[d, 'target_median']:.3f}, "
                         f"p90 {enough.loc[d, 'target_p90']:.3f}, n = {int(enough.loc[d, 'n_target_cells'])})")
            elif d in t.index:
                log.info(f"  design {d}: only {int(t.loc[d, 'n_target_cells'])} annotated target cells, "
                         f"excluded from the intensity ranking")
        log.info(f"abundance: highlighted designs rank (of {len(t)}) by p90: "
                 + ", ".join(f"{d}: {list(t.index).index(d) + 1}" for d in hl if d in t.index))
        for d in [int(x) for x in cfg["reference"]]:
            if d in t.index:
                log.info(f"reference {d}: rank {list(t.index).index(d) + 1}, p90 {t.loc[d, 'p90']:.3f}, "
                         f"frac positive {t.loc[d, 'frac_positive']:.4f}, category {t.loc[d, 'category']}")
        # the columns the referee points at: the neighbours of the highlighted block in the published order
        pos = sorted(order.index(x) for x in cfg["highlight"] if x in order)
        nb = [order[i] for i in range(max(0, pos[0] - 4), min(len(order), pos[-1] + 5))]
        log.info("published x order around the highlighted block (left to right): " + ", ".join(nb))
        log.info("those neighbours:\n" + t.loc[[int(x) for x in nb if int(x) in t.index],
                 ["x_position", "p90", "frac_positive", "frac_target_type", "category", "role"]]
                 .sort_values("x_position").round(4).to_string())

        # (ii) is the within-design spread a cell-type mixture?
        # the notebook's percentile gate sits at essentially zero expression, so the fraction it calls
        # positive is dominated by negative cells; mean expression is the statistic that tracks composition.
        # Spearman over all designs is diluted by the many designs with no target cells at all, whose rank
        # order among themselves is noise, so it is also reported on the designs where the type is present.
        for stat in ["mean", "frac_positive"]:
            r, p = spearmanr(t.frac_target_type, t[stat])
            rp, pp = pearsonr(t.frac_target_type, t[stat])
            log.info(f"across all {len(t)} designs, fraction {cfg['types']} vs {stat} {m}: "
                     f"Spearman rho = {r:.3f} (p = {p:.2g}), Pearson r = {rp:.3f} (p = {pp:.2g})")
        pres = t[t.frac_target_type > .01]
        r, p = spearmanr(pres.frac_target_type, pres["mean"])
        log.info(f"restricted to the {len(pres)} designs where {cfg['types']} exceed 1% of cells: "
                 f"Spearman rho = {r:.3f} (p = {p:.2g})")
        bym = df.groupby("is_target_type", observed=True)[m].describe()
        log.info(f"per-cell {m} by whether the cell is annotated {cfg['types']}:\n"
                 + bym.round(3).to_string())

    # ------------------------------------------------------------------ figure
    fig, axes = plt.subplots(3, 2, figsize=(15.5, 12.4))
    for j, (name, (t, df, gate, order, cfg)) in enumerate(summaries.items()):
        m = cfg["marker"]
        ax = axes[0, j]
        rng = np.random.default_rng(0)
        for role, alpha, size, z in [("other", .15, 1.6, 1), ("positive reference", .45, 2.0, 2),
                                     ("generated (highlighted)", .45, 2.0, 3)]:
            dd = df[[t.loc[int(x), "role"] == role if int(x) in t.index else False
                     for x in df.experiment_number]]
            if not len(dd):
                continue
            x = np.array([order.index(v) for v in dd.experiment_number], float)
            x = x + rng.uniform(-.32, .32, len(x))
            key = {"other": "other", "positive reference": "reference",
                   "generated (highlighted)": "generated"}[role]
            ax.scatter(x, dd[m], s=size, c=COL[key], alpha=alpha, lw=0, zorder=z,
                       label={"other": "other designs", "positive reference": "positive reference design",
                              "generated (highlighted)": "generated (LabCompass)"}[role], rasterized=True)
        top = t.head(5).index.tolist() + [int(x) for x in cfg["reference"] if int(x) in t.index]
        for d in dict.fromkeys(top):
            ax.annotate(str(d), (t.loc[d, "x_position"], t.loc[d, "p99"]), (0, 6),
                        textcoords="offset points", ha="center", fontsize=7,
                        color=COL["generated"] if t.loc[d, "role"].startswith("generated")
                        else COL["reference"] if t.loc[d, "role"] == "positive reference" else "0.35")
        ax.set_xticks([])
        ax.set_xlabel("Designs (published order)", fontsize=9)
        ax.set_ylabel(f"{m} expression", fontsize=9)
        ax.set_title(f"{'AB'[j]}  {cfg['title']}: every column identified", fontsize=10, loc="left")
        ax.set_ylim(bottom=0)
        h, l = ax.get_legend_handles_labels()
        ax.legend(h, l, fontsize=7.5, frameon=False, markerscale=4, loc="upper left")
        ax.spines[["top", "right"]].set_visible(False)

        ax = axes[1, j]
        sub = df[df.cell_type.astype(str) != "nan"]
        a_ = sub.loc[sub.is_target_type, m]
        b_ = sub.loc[~sub.is_target_type, m]
        bins = np.linspace(0, float(np.percentile(sub[m], 99.9)), 80)
        ax.hist(b_, bins=bins, color="0.7", alpha=.85, density=True,
                label=f"all other cell types (n = {len(b_):,})")
        ax.hist(a_, bins=bins, color=COL["generated"], alpha=.6, density=True,
                label=f"{' + '.join(cfg['types'])} (n = {len(a_):,})")
        ax.axvline(gate, color="k", ls="--", lw=1)
        ax.text(gate, ax.get_ylim()[1] * .95, f" gate ({cfg['pct']}th pct)", fontsize=7, va="top")
        ax.set_yscale("log")
        ax.set_xlabel(f"{m} expression (per cell)", fontsize=9)
        ax.set_ylabel("density (log)", fontsize=9)
        rp, _ = pearsonr(t.frac_target_type, t["mean"])
        ax.set_title(f"{'CD'[j]}  a cell-type mixture, not assay noise\n     across designs, mean {m} "
                     f"tracks the target-cell fraction (r = {rp:.2f})", fontsize=9.5, loc="left")
        ax.legend(fontsize=7.5, frameon=False)
        ax.spines[["top", "right"]].set_visible(False)

        # third row: intensity of the marker among the cells that carry it, which the stripplot shows as
        # the height of the upper cloud and which is a different question from how many cells carry it
        ax = axes[2, j]
        enough = t[t.n_target_cells >= 50].sort_values("target_median", ascending=False)
        pick = list(dict.fromkeys(list(enough.head(8).index)
                                  + [int(x) for x in cfg["highlight"] if int(x) in enough.index]
                                  + [int(x) for x in cfg["reference"] if int(x) in enough.index]))
        pick = sorted(pick, key=lambda d: -enough.loc[d, "target_median"])
        data = [df[(df.experiment_number == str(d)) & df.is_target_type][m].values for d in pick]
        bp = ax.boxplot(data, positions=np.arange(len(pick)), widths=.62, showfliers=False,
                        patch_artist=True, medianprops=dict(color="k", lw=1.2))
        for patch, d in zip(bp["boxes"], pick):
            role = t.loc[d, "role"]
            patch.set_facecolor(COL["generated"] if role.startswith("generated")
                                else COL["reference"] if role == "positive reference" else COL["other"])
            patch.set_alpha(.85)
        ax.set_xticks(np.arange(len(pick)))
        ax.set_xticklabels([f"{d}\nn={int(t.loc[d, 'n_target_cells'])}" for d in pick], fontsize=7)
        ax.set_ylabel(f"{m} in {' + '.join(cfg['types'])} cells", fontsize=9)
        ax.set_title(f"{'EF'[j]}  intensity: how bright the marker-carrying cells are "
                     f"(designs with \u2265 50 such cells)", fontsize=9.5, loc="left")
        ax.spines[["top", "right"]].set_visible(False)

    fig.suptitle("Figure 4E re-examined: identity of the high-marker designs, the origin of the "
                 "within-design spread, and abundance versus intensity", fontsize=12)
    fig.tight_layout(rect=(0, 0, 1, .96))
    fig.savefig(out / "fig4e_identified.png", dpi=220)
    fig.savefig(out / "fig4e_identified.svg")
    log.info(f"written to {out}")


if __name__ == "__main__":
    main()
