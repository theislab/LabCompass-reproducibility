"""Fig. 4E marker panels computed on the complete flow data, not the 500k-per-loop subsamples.

Fig. 4E is drawn from three objects that were each capped at 500,000 cells and balanced across the designs
they happen to contain: 122 Loop 1 designs at 4,098 cells each, 9 Loop 2 designs at 55,555 and 4 Loop 2.5
designs at 125,000. Concatenating them puts columns of very different depth on one axis, so a column's
apparent height and its reach into the tail partly reflect how many cells it contributed.

This reads the complete objects instead (loop1 52.1M cells, loop2 56.2M cells; dense float32, so only the
two marker columns and experiment_number are pulled, in row chunks) and reports, per design:

  * the true number of cells measured;
  * the full distribution of the marker as quantiles, which do not depend on how many cells a design has;
  * the same statistics on an equal-size sample per design, drawn from the complete data rather than from a
    pre-made subsample, so the stripplot is comparable column to column.

The annotated cell type is not available on the complete objects (it lives on the processed 500k-residual
files), so the mixture panels of R2_fig4e_designs.py stay on the annotated data; nothing here depends on it.

Read-only; writes only to --out-dir.
"""
import argparse
import logging
from pathlib import Path

import h5py
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[2]
PF = REPO / "project_folder"
log = logging.getLogger("R2-fig4e-full")

MARKERS = ["CD41a", "CD235a"]
PANELS = {"CD41a": dict(highlight=["239", "240", "248"],
                        exclude=["241", "242", "243", "244", "245", "246", "247", "249", "250", "251", "252"],
                        reference=["210"], title="MgkPro-enriching designs"),
          "CD235a": dict(highlight=["241", "242", "249"],
                         exclude=["239", "240", "243", "244", "245", "246", "247", "248", "250", "251"],
                         reference=["1178", "1100", "1099"], title="EryPro-enriching designs")}
COL = {"generated": "#780000", "reference": "#0a9396", "other": "#9a9a9a"}
QS = [.5, .75, .9, .95, .99, .999, 1.0]


def read_markers(path, markers, chunk=4_000_000):
    """experiment_number and the named marker columns of a dense .h5ad, without loading the rest."""
    with h5py.File(path) as h:
        var = [v.decode() if isinstance(v, bytes) else v for v in h["var"][h["var"].attrs["_index"]][:]]
        idx = [var.index(m) for m in markers]
        X = h["X"]
        n = X.shape[0]
        cols = {m: np.empty(n, dtype=np.float32) for m in markers}
        for a in range(0, n, chunk):
            b = min(a + chunk, n)
            block = X[a:b, :]
            for m, i in zip(markers, idx):
                cols[m][a:b] = block[:, i]
        e = h["obs/experiment_number"]
        if isinstance(e, h5py.Group):                       # categorical
            cats = [c.decode() if isinstance(c, bytes) else c for c in e["categories"][:]]
            design = pd.Categorical.from_codes(e["codes"][:], cats).astype(str)
        else:
            design = np.array([v.decode() if isinstance(v, bytes) else v for v in e[:]])
    df = pd.DataFrame(cols)
    df["experiment_number"] = pd.Series(design).astype(str).values
    return df


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--full", nargs="+", default=[PF / "output/loops/data/loop1/adata_full.h5ad",
                                                  PF / "output/loops/data/loop2/adata_full.h5ad"])
    ap.add_argument("--accounting", default=PF / "revisions/loop_accounting/loop_accounting.xlsx")
    ap.add_argument("--equal-cells", type=int, default=20000)
    ap.add_argument("--positive-threshold", type=float, default=0.1,
                    help="in the stripplot, show only cells above this expression. On the annotated data "
                         "the cells that are not of the marker's cell type sit below it (75th percentile "
                         "0.009 for CD41a, 0.043 for CD235a), so this keeps the positive population and "
                         "drops the floor of negative cells that carries no information in a stripplot")
    ap.add_argument("--proportion", type=float, default=0.02,
                    help="fraction of each design's cells for the stripplot that keeps true relative depth")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out-dir", default=PF / "revisions/R2_fig4e_full")
    a = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    out = Path(a.out_dir); out.mkdir(parents=True, exist_ok=True)

    parts = []
    for f in a.full:
        log.info(f"reading {f}")
        d = read_markers(Path(f), MARKERS)
        log.info(f"  {len(d):,} cells, {d.experiment_number.nunique()} designs")
        parts.append(d)
    df = pd.concat(parts, ignore_index=True)
    log.info(f"complete data: {len(df):,} cells, {df.experiment_number.nunique()} designs")

    acc = pd.read_excel(a.accounting, sheet_name="All designs").set_index("design")
    counts = df.experiment_number.value_counts()
    log.info(f"cells per design: min {counts.min():,}, median {int(counts.median()):,}, max {counts.max():,}")

    rng = np.random.default_rng(a.seed)
    eq = (df.groupby("experiment_number", group_keys=False)
            .apply(lambda d: d.sample(min(len(d), a.equal_cells), random_state=a.seed)))
    log.info(f"equal-size sample: {a.equal_cells} per design where available -> {len(eq):,} cells")

    fig, axes = plt.subplots(2, 2, figsize=(15.5, 8.8))
    for j, m in enumerate(MARKERS):
        cfg = PANELS[m]
        for row, (data, lab) in enumerate([(df, "complete data"),
                                           (eq, f"{a.equal_cells:,} cells per design")]):
            sub = data[~data.experiment_number.isin(cfg["exclude"])]
            order = sorted(sub.experiment_number.unique())
            g = sub.groupby("experiment_number")[m]
            q = g.quantile(QS).unstack()
            q.columns = [f"q{int(x * 1000)}" for x in QS]
            q["n_cells"] = g.size()
            q["role"] = np.where([d in cfg["highlight"] for d in q.index], "generated",
                        np.where([d in cfg["reference"] for d in q.index], "reference", "other"))
            if row == 0:
                q.to_csv(out / f"{m}_per_design_full.csv")
                log.info(f"\n===== {m}, complete data: top 10 designs by the 99th percentile =====\n"
                         + q.sort_values("q990", ascending=False)
                           .head(10)[["n_cells", "q500", "q900", "q990", "q1000", "role"]].round(4).to_string())
                for d in cfg["highlight"] + cfg["reference"]:
                    if d in q.index:
                        r = q.loc[d]
                        log.info(f"  {d} ({r.role}): n = {int(r.n_cells):,}, median {r.q500:.3f}, "
                                 f"p90 {r.q900:.3f}, p99 {r.q990:.3f}, max {r.q1000:.3f}")

            ax = axes[row, j]
            x = np.arange(len(order))
            for role in ["other", "reference", "generated"]:
                sel = [i for i, d in enumerate(order) if q.loc[d, "role"] == role]
                if not sel:
                    continue
                ax.vlines([x[i] for i in sel], [q.loc[order[i], "q500"] for i in sel],
                          [q.loc[order[i], "q990"] for i in sel], color=COL[role],
                          lw=1.6 if role != "other" else .8, alpha=.95 if role != "other" else .5,
                          label={"other": "other designs", "reference": "positive reference",
                                 "generated": "generated (LabCompass)"}[role])
                ax.scatter([x[i] for i in sel], [q.loc[order[i], "q500"] for i in sel], s=7,
                           color=COL[role], zorder=3)
            for d in list(q.sort_values("q990", ascending=False).head(4).index) + cfg["reference"]:
                if d in order:
                    ax.annotate(d, (order.index(d), q.loc[d, "q990"]), (0, 4), textcoords="offset points",
                                ha="center", fontsize=7,
                                color=COL[q.loc[d, "role"]] if q.loc[d, "role"] != "other" else "0.35")
            ax.set_xticks([])
            ax.set_xlabel("Designs (published order)", fontsize=9)
            ax.set_ylabel(f"{m}: median to 99th percentile", fontsize=9)
            ax.set_title(f"{'ABCD'[row * 2 + j]}  {cfg['title']} — {lab}", fontsize=10, loc="left")
            ax.legend(fontsize=7.5, frameon=False, loc="upper left")
            ax.spines[["top", "right"]].set_visible(False)

    fig.suptitle("Figure 4E on the complete flow data: per-design marker distributions, summarised so that "
                 "they do not depend on how many cells a design contributed", fontsize=11.5)
    fig.tight_layout(rect=(0, 0, 1, .95))
    fig.savefig(out / "fig4e_full.png", dpi=220)

    # the published panel's own form, drawn from the complete data: a point per cell. Two rows, because a
    # stripplot cannot show both at once - the top row gives every design the same number of cells, so the
    # columns are comparable; the bottom row keeps each design's true relative depth (a fixed fraction of
    # its cells), which is what the published panel does and why some columns reach further into the tail.
    prop = (df.groupby("experiment_number", group_keys=False)
              .apply(lambda d: d.sample(max(1, int(len(d) * a.proportion)), random_state=a.seed)))
    log.info(f"proportional sample ({a.proportion:.1%} of each design): {len(prop):,} cells, "
             f"per design {prop.experiment_number.value_counts().min():,}"
             f"-{prop.experiment_number.value_counts().max():,}")
    for m in MARKERS:
        npos = df[df[m] > a.positive_threshold].experiment_number.value_counts()
        frac = (npos / df.experiment_number.value_counts()).dropna().sort_values(ascending=False)
        log.info(f"\n{m} > {a.positive_threshold:g}: {int(npos.sum()):,} cells "
                 f"({npos.sum() / len(df):.2%} of all); designs with the largest positive fraction:\n"
                 + frac.head(8).round(4).to_string())
    rng2 = np.random.default_rng(a.seed)
    fig, axes = plt.subplots(2, 2, figsize=(15.5, 8.8))
    for j, m in enumerate(MARKERS):
        cfg = PANELS[m]
        for row, (data, lab) in enumerate([(eq, f"{a.equal_cells:,} cells per design (comparable columns)"),
                                           (prop, f"{a.proportion:.0%} of every design's cells "
                                                  f"(true relative depth, as published)")]):
            sub = data[~data.experiment_number.isin(cfg["exclude"])]
            order = sorted(sub.experiment_number.unique())      # every design keeps its column position
            sub = sub[sub[m] > a.positive_threshold]            # positives only; the floor is uninformative
            pos = {d: i for i, d in enumerate(order)}
            role = {d: ("generated" if d in cfg["highlight"] else
                        "reference" if d in cfg["reference"] else "other") for d in order}
            ax = axes[row, j]
            for r, alpha, size, z in [("other", .12, 1.4, 1), ("reference", .4, 1.9, 2),
                                      ("generated", .4, 1.9, 3)]:
                sel = sub[[role[d] == r for d in sub.experiment_number]]
                if not len(sel):
                    continue
                x = np.array([pos[d] for d in sel.experiment_number], float)
                x = x + rng2.uniform(-.34, .34, len(x))
                ax.scatter(x, sel[m], s=size, c=COL[r], alpha=alpha, lw=0, zorder=z, rasterized=True,
                           label={"other": "other designs", "reference": "positive reference design",
                                  "generated": "generated (LabCompass)"}[r])
            for d in cfg["highlight"] + cfg["reference"]:
                if d in pos:
                    ax.annotate(d, (pos[d], sub[sub.experiment_number == d][m].max()), (0, 4),
                                textcoords="offset points", ha="center", fontsize=7, color=COL[role[d]])
            ax.set_xticks([])
            ax.set_xlabel("Designs (published order)", fontsize=9)
            ax.set_ylabel(f"{m} expression (cells > {a.positive_threshold:g})", fontsize=9)
            ax.set_ylim(bottom=a.positive_threshold)
            ax.set_title(f"{'ABCD'[row * 2 + j]}  {cfg['title']} \u2014 {lab}", fontsize=9.5, loc="left")
            ax.legend(fontsize=7.5, frameon=False, markerscale=5, loc="upper left")
            ax.spines[["top", "right"]].set_visible(False)
    fig.suptitle(f"Figure 4E redrawn as the published stripplot, complete flow data, "
                 f"cells above {a.positive_threshold:g} only", fontsize=11.5)
    fig.tight_layout(rect=(0, 0, 1, .95))
    fig.savefig(out / "fig4e_full_stripplot.png", dpi=220)
    log.info(f"written to {out}")


if __name__ == "__main__":
    main()
