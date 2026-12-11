"""Does enrichment of a cell type come with fewer cells overall, or fewer cells of other lineages? (referee point)

One point per design and run (median over its wells). Designs proposed by the model ("generated": generated or
supplemented loop designs) are marked apart from measured designs (screen, held-out retrievals, base/controls).

1. Per cell type T (pooled_fraction_vs_cells.png, per_run_<T>.png, slopes_forest.png): enrichment of T vs
   total cells and vs the absolute cells of each of the three lineages T does not belong to.
   Pooled across runs: cells relative to the run median (log2), enrichment = log2(share of T / run median share);
   slope from OLS with run fixed effects = change in cells (log2) per doubling of the share of T (0 = no change).
2. Cell-type agnostic (agnostic_total_cells.png): total cells of generated vs measured designs, within the
   validation runs that contain both (wells as points, absolute numbers) and pooled over all runs (fold
   expansion per design; across runs this mixes run effects such as donors and culture length).
3. Composition entropy (entropy_vs_total.png): total cells vs normalised Shannon entropy of the composition
   (0 = a single cell type, 1 = all types equally), per run and pooled.

Input: wells_absolute.csv from absolute_counts.py (PROVISIONAL bead-count formula). Writes only to --out-dir.
"""

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import statsmodels.formula.api as smf
from scipy.stats import mannwhitneyu, spearmanr

TARGETS = {"late_MgkPro": "MgkPro", "EryPro": "EryPro", "CD16Mono": "CD16Mono", "CD14Mono": "CD14Mono",
           "preProB": "Pre-ProB", "HSCs": "pHSC"}
LINEAGES = {
    "Ery/Mgk": ["EryPro", "late_MgkPro", "MgKEryPro1", "MgKEryPro2", "MPP_MgkEry"],
    "Myeloid": ["CD14Mono", "CD16Mono", "Early_GMP", "GMP-Neutro", "GMP_cycling", "EosBasMast1", "EosBasMast2",
                "EosBasMast3", "pre_cDC1", "pre_cDC2"],
    "Lymphoid": ["LMPP-CLP", "MLP", "ProB", "preProB"],
    "Stem/progenitor": ["HSCs", "MPP", "earlyMPP", "CyclingPro1", "CyclingPro2"],
}
LINEAGE_OF = {ct: lin for lin, cts in LINEAGES.items() for ct in cts}
COLORS = {"measured": "#9e9e9e", "generated": "#d62728"}


def lin_key(lin):
    return lin.replace("/", "_")


def design_table(w):
    w = w[w.excluded.fillna("") == ""].copy()
    props = [c for c in w.columns if c.startswith("prop_")]
    missing = sorted(set(c[5:] for c in props) - set(LINEAGE_OF))
    if missing:
        raise ValueError(f"cell types without a lineage: {missing}")
    cat = w["selection category"].fillna("")
    w["kind"] = np.where(cat.str.startswith(("Generated", "Supplemented")), "generated", "measured")
    agg = {"total_cells": "median", "kind": "first", "selection category": "first", "loop": "first",
           "counts_source_cell_phenotype": "first", "days_of_culture_harvest": "first"}
    agg |= {c: "mean" for c in props}
    d = w.groupby(["experiment_id", "experiment_number"]).agg(agg).reset_index()
    d["fold_expansion"] = d.total_cells / d.counts_source_cell_phenotype
    d["run_median_total"] = d.groupby("experiment_id").total_cells.transform("median")
    d["rel_total"] = np.log2(d.total_cells / d.run_median_total)
    P = d[props].to_numpy()
    P = P / P.sum(1, keepdims=True)
    with np.errstate(divide="ignore", invalid="ignore"):
        H = -np.nansum(np.where(P > 0, P * np.log(P), 0), axis=1)
    d["entropy"] = H / np.log(len(props))
    d["dominant"] = [props[i][5:] for i in P.argmax(1)]
    for lin, cts in LINEAGES.items():
        k = lin_key(lin)
        d[f"abs_lin_{k}"] = d.total_cells * d[[f"prop_{c}" for c in cts]].sum(1)
        floor = max(d.loc[d[f"abs_lin_{k}"] > 0, f"abs_lin_{k}"].min() / 2, 1.0)
        med = d.groupby("experiment_id")[f"abs_lin_{k}"].transform("median").clip(lower=floor)
        d[f"rel_lin_{k}"] = np.log2(d[f"abs_lin_{k}"].clip(lower=floor) / med)
    for t, name in TARGETS.items():
        d[f"for_{t}"] = d["selection category"].fillna("").str.contains(f"{name} target", regex=False)
        eps = max(d.loc[d[f"prop_{t}"] > 0, f"prop_{t}"].min() / 2, 1e-5)
        med = d.groupby("experiment_id")[f"prop_{t}"].transform("median").clip(lower=eps)
        d[f"enr_{t}"] = np.log2(d[f"prop_{t}"].clip(lower=eps) / med)
    return d


def other_lineages(t):
    return [lin for lin in LINEAGES if lin != LINEAGE_OF[t]]


def scatter(ax, g, xcol, ycol, own=None, logy=False):
    for kind in ("measured", "generated"):
        s = g[g.kind == kind]
        ax.scatter(s[xcol], s[ycol], s=13, c=COLORS[kind], alpha=0.8, lw=0, label=kind, zorder=2)
    if own is not None:
        o = g[g[own]]
        ax.scatter(o[xcol], o[ycol], s=40, facecolors="none", edgecolors="black", lw=0.9, zorder=3,
                   label="generated for this cell type")
    if logy:
        ax.set_yscale("log")


def fit_slope(d, xcol, ycol):
    fit = smf.ols(f"Q('{ycol}') ~ Q('{xcol}') + C(experiment_id)", data=d).fit()
    k = f"Q('{xcol}')"
    lo, hi = fit.conf_int().loc[k].values
    base = fit.params["Intercept"] + np.mean([v for n, v in fit.params.items() if n.startswith("C(")] + [0])
    return fit.params[k], lo, hi, fit.pvalues[k], base


def pooled(d, out, tag):
    nrow = 1 + 3
    fig, axes = plt.subplots(nrow, len(TARGETS), figsize=(3.0 * len(TARGETS), 2.6 * nrow), squeeze=False)
    rows = []
    for j, t in enumerate(TARGETS):
        x = f"enr_{t}"
        ys = [("rel_total", "total cells")] + [(f"rel_lin_{lin_key(l)}", f"{l} cells") for l in other_lineages(t)]
        for i, (ycol, lab) in enumerate(ys):
            ax = axes[i, j]
            scatter(ax, d, x, ycol, own=f"for_{t}")
            b, lo, hi, p, base = fit_slope(d, x, ycol)
            xs = np.linspace(d[x].min(), d[x].max(), 50)
            ax.plot(xs, base + b * xs, color="black", lw=1.2, label="pooled fit (run effects)")
            ax.axhline(0, color="grey", lw=0.5, ls=":")
            ax.axvline(0, color="grey", lw=0.5, ls=":")
            rows.append({"target": t, "y": lab, "slope_log2_per_doubling": b, "ci_low": lo, "ci_high": hi, "p": p,
                         "n_designs": len(d), "n_runs": d.experiment_id.nunique()})
            ax.set_title(f"{t} -> {lab}\nslope {b:+.2f} [{lo:+.2f}, {hi:+.2f}] per doubling", fontsize=7)
            ax.set_ylabel(f"{lab} (log2 vs run median)", fontsize=7)
            ax.tick_params(labelsize=6)
            if i == nrow - 1:
                ax.set_xlabel(f"{t} enrichment (log2 vs run median share)", fontsize=7)
    axes[0, 0].legend(fontsize=6, loc="lower left")
    fig.suptitle("Enrichment of a cell type vs total cells and the cells of the other three lineages "
                 f"(one point per design and run, all runs). {tag}", fontsize=9)
    fig.tight_layout()
    fig.savefig(out / "pooled_fraction_vs_cells.png", dpi=150)
    plt.close(fig)
    return pd.DataFrame(rows)


PRETTY = {"late_MgkPro": "MgkPro", "EryPro": "EryPro", "CD16Mono": "CD16 Mono", "CD14Mono": "CD14 Mono",
          "preProB": "Pre-ProB", "HSCs": "HSC"}


def top_vs_rest(d, q):
    """For each enriched cell type T: designs in the top q of their run by the fraction of T vs the other designs
    of the same run; top q ranked across all designs. Ratio of cells (total and per other lineage) from OLS on log2 cells with run effects."""
    rows = []
    for t in TARGETS:
        # rank across all designs (within-run ranks pick noise for cell types absent from a run);
        # the comparison itself stays within run (run effects)
        cut = d[f"prop_{t}"].quantile(1 - q)
        g = d.assign(top=(d[f"prop_{t}"] >= cut).astype(int))
        ys = [("total_cells", "all cells")] + [(f"abs_lin_{lin_key(l)}", f"{l.lower()} cells")
                                                for l in other_lineages(t)]
        for ycol, lab in ys:
            floor = max(g.loc[g[ycol] > 0, ycol].min() / 2, 1.0)
            g["_y"] = np.log2(g[ycol].clip(lower=floor))
            fit = smf.ols("_y ~ top + C(experiment_id)", data=g).fit()
            lo, hi = fit.conf_int().loc["top"].values
            rows.append({"target": t, "cells": lab, "top_fraction": q, "fraction_cutoff": cut,
                         "top_designs": ",".join(str(x) for x in g.loc[g.top == 1, "experiment_number"]),
                         "n_top": int(g.top.sum()),
                         "n_rest": int((1 - g.top).sum()), "ratio": 2 ** fit.params["top"],
                         "ci_low": 2 ** lo, "ci_high": 2 ** hi, "p": fit.pvalues["top"]})
    return pd.DataFrame(rows)


PRETTY = {"late_MgkPro": "MgkPro", "EryPro": "EryPro", "CD16Mono": "CD16 Mono", "CD14Mono": "CD14 Mono",
          "preProB": "Pre-ProB", "HSCs": "HSC"}


def forest(res, out, fname):
    q = int(round(res.top_fraction.iloc[0] * 100))
    labels, colors, ypos, seps, y = [], [], [], [], 0
    for t in TARGETS:
        s = res[res.target == t]
        y0 = y
        for _, r in s.iterrows():
            labels.append(r.cells)
            colors.append("black" if r.cells == "all cells" else "#4c72b0")
            ypos.append(y)
            y += 1
        seps.append((y0, y - 1, PRETTY[t]))
        y += 0.8
    h = 0.32 * y + 1.6
    fig, ax = plt.subplots(figsize=(7.0, h))
    for (_, r), yy, c in zip(res.iterrows(), ypos, colors):
        ax.plot([r.ci_low, r.ci_high], [yy, yy], color=c, lw=1.6)
        ax.scatter([r.ratio], [yy], color=c, s=28, zorder=3)
    ax.axvline(1, color="grey", lw=0.9, ls="--")
    ax.set_xscale("log", base=2)
    ticks = [0.125, 0.25, 0.5, 1, 2, 4, 8]
    ax.set_xticks(ticks)
    ax.set_xticklabels(["1/8", "1/4", "1/2", "1x", "2x", "4x", "8x"], fontsize=8)
    ax.set_xlim(0.08, 9)
    ax.set_yticks(ypos)
    ax.set_yticklabels(labels, fontsize=8)
    ax.invert_yaxis()
    for i, (y0, y1, name) in enumerate(seps):
        cut = res.loc[res.target == [k for k, v in PRETTY.items() if v == name][0], "fraction_cutoff"].iloc[0]
        ax.text(-0.47, (y0 + y1) / 2, f"Top {q}%\n{name}\n", transform=ax.get_yaxis_transform(),
                ha="right", va="center", fontsize=9, fontweight="bold", linespacing=1.3)
        ax.text(-0.47, (y0 + y1) / 2 + 0.75, f"(>{cut:.1%} of cells)", transform=ax.get_yaxis_transform(),
                ha="right", va="center", fontsize=7, color="0.35")
        if i % 2:
            ax.axhspan(y0 - 0.45, y1 + 0.45, color="0.95", zorder=0)
    ax.text(0.02, 1.01, "fewer cells", transform=ax.transAxes, ha="left", va="bottom", fontsize=8, color="0.3")
    ax.text(0.98, 1.01, "more cells", transform=ax.transAxes, ha="right", va="bottom", fontsize=8, color="0.3")
    ax.set_xlabel("Cells relative to the other designs of the same run", fontsize=9)
    fig.suptitle("Do the designs richest in a cell type have fewer cells?", fontsize=10)
    fig.subplots_adjust(left=0.45, right=0.96, top=1 - 0.9 / h, bottom=1.0 / h)
    fig.savefig(out / fname, dpi=200)
    plt.close(fig)


def forest_continuous(slopes, out):
    """Continuous version: one fit across all designs per (cell type, cell group); bar = 2 ** slope = cells of a
    design with twice the fraction of the cell type, relative to a design of the same run with half of it."""
    labels, colors, ypos, seps, rows, y = [], [], [], [], [], 0
    for t in TARGETS:
        s = slopes[slopes.target == t]
        y0 = y
        for _, r in s.iterrows():
            labels.append("all cells" if r.y == "total cells" else r.y.replace(" cells", "").lower() + " cells")
            colors.append("black" if r.y == "total cells" else "#4c72b0")
            rows.append(r)
            ypos.append(y)
            y += 1
        seps.append((y0, y - 1, PRETTY[t]))
        y += 0.8
    h = 0.32 * y + 1.6
    fig, ax = plt.subplots(figsize=(7.0, h))
    for r, yy, c in zip(rows, ypos, colors):
        ax.plot([2 ** r.ci_low, 2 ** r.ci_high], [yy, yy], color=c, lw=1.6)
        ax.scatter([2 ** r.slope_log2_per_doubling], [yy], color=c, s=28, zorder=3)
    ax.axvline(1, color="grey", lw=0.9, ls="--")
    ax.set_xscale("log", base=2)
    ticks = [0.5, 0.71, 1, 1.41, 2, 2.83]
    ax.set_xticks(ticks)
    ax.set_xticklabels(["0.5x", "0.7x", "1x", "1.4x", "2x", "2.8x"], fontsize=8)
    ax.set_xlim(0.45, 3.0)
    ax.set_yticks(ypos)
    ax.set_yticklabels(labels, fontsize=8)
    ax.invert_yaxis()
    for i, (y0, y1, name) in enumerate(seps):
        ax.text(-0.47, (y0 + y1) / 2, f"{name} at 2x\nthe run's typical\nfraction", transform=ax.get_yaxis_transform(), ha="right",
                va="center", fontsize=9, fontweight="bold", linespacing=1.3)
        if i % 2:
            ax.axhspan(y0 - 0.45, y1 + 0.45, color="0.95", zorder=0)
    ax.text(0.02, 1.01, "fewer cells", transform=ax.transAxes, ha="left", va="bottom", fontsize=8, color="0.3")
    ax.text(0.98, 1.01, "more cells", transform=ax.transAxes, ha="right", va="bottom", fontsize=8, color="0.3")
    ax.set_xlabel("Cells relative to the run's typical design", fontsize=9)
    fig.suptitle("Designs enriched for a cell type: change in cell numbers", fontsize=10)
    fig.subplots_adjust(left=0.45, right=0.96, top=1 - 0.9 / h, bottom=1.0 / h)
    fig.savefig(out / "slopes_forest_continuous.png", dpi=200)
    plt.close(fig)


FRACTION_BINS = [(0.01, 0.05, "1-5%"), (0.05, 0.20, "5-20%"), (0.20, 1.01, ">20%")]


def by_fraction_bin(d, out):
    """Total cells and cells of all other lineages, for designs in increasing bins of the fraction of T, relative
    to the designs of the same run with < 1% of T (OLS on log2 cells with run effects)."""
    rows = []
    for t in TARGETS:
        f = d[f"prop_{t}"]
        g = d.assign(bin="<1%")
        for lo, hi, lab in FRACTION_BINS:
            g.loc[(f >= lo) & (f < hi), "bin"] = lab
        g["other"] = g.total_cells * (1 - f)
        for ycol, lab in (("total_cells", "all cells"), ("other", f"all cells except {PRETTY[t]}")):
            g["_y"] = np.log2(g[ycol].clip(lower=1))
            fit = smf.ols("_y ~ C(bin, Treatment('<1%')) + C(experiment_id)", data=g).fit()
            ci = fit.conf_int()
            for _, _, b in FRACTION_BINS:
                n = int((g.bin == b).sum())
                k = f"C(bin, Treatment('<1%'))[T.{b}]"
                if n < 3 or k not in fit.params:
                    continue
                rows.append({"target": t, "cells": lab, "bin": b, "n_designs": n, "ratio": 2 ** fit.params[k],
                             "ci_low": 2 ** ci.loc[k, 0], "ci_high": 2 ** ci.loc[k, 1], "p": fit.pvalues[k]})
    r = pd.DataFrame(rows)
    r.to_csv(out / "cells_by_fraction_bin.csv", index=False)
    targets = [t for t in TARGETS if (r.target == t).any()]
    fig, axes = plt.subplots(1, len(targets), figsize=(2.3 * len(targets) + 0.5, 3.6), sharey=True, squeeze=False)
    for j, t in enumerate(targets):
        ax = axes[0, j]
        for (lab, grp), off, c in zip(r[r.target == t].groupby("cells", sort=False), (-0.1, 0.1),
                                      ("black", "#4c72b0")):
            xs = [ [b for _, _, b in FRACTION_BINS].index(b) + off for b in grp.bin]
            ax.errorbar(xs, grp.ratio, yerr=[grp.ratio - grp.ci_low, grp.ci_high - grp.ratio], fmt="o", color=c,
                        ms=4, lw=1.2, capsize=0, label="all cells" if c == "black" else "all other cell types")
            for x, n, yv in zip(xs, grp.n_designs, grp.ci_high):
                if c == "black":
                    ax.text(x + 0.1, yv * 1.15, f"n={n}", ha="center", fontsize=6, color="0.4")
        ax.axhline(1, color="grey", lw=0.8, ls="--")
        ax.set_yscale("log", base=2)
        ax.set_yticks([0.125, 0.25, 0.5, 1, 2, 4, 8])
        ax.set_yticklabels(["1/8", "1/4", "1/2", "1x", "2x", "4x", "8x"], fontsize=7)
        ax.set_ylim(0.08, 12)
        ax.set_xticks(range(len(FRACTION_BINS)))
        ax.set_xticklabels([b for _, _, b in FRACTION_BINS], fontsize=8)
        ax.set_xlim(-0.5, len(FRACTION_BINS) - 0.5)
        ax.set_title(PRETTY[t], fontsize=10)
        ax.set_xlabel(f"{PRETTY[t]} fraction", fontsize=8)
        if j == 0:
            ax.set_ylabel("Cells vs designs with <1% (same run)", fontsize=8)
    axes[0, 0].legend(fontsize=7, frameon=False, loc="lower left")
    fig.tight_layout()
    fig.savefig(out / "cells_by_fraction_bin.png", dpi=200)
    plt.close(fig)
    return r


def per_run(d, t, out, tag):
    runs = sorted(d.experiment_id.unique())
    ys = [("total_cells", "total cells")] + [(f"abs_lin_{lin_key(l)}", f"{l} cells") for l in other_lineages(t)]
    fig, axes = plt.subplots(len(ys), len(runs), figsize=(2.4 * len(runs), 2.3 * len(ys)), squeeze=False)
    rows = []
    for j, run in enumerate(runs):
        g = d[d.experiment_id == run]
        for i, (ycol, lab) in enumerate(ys):
            ax = axes[i, j]
            scatter(ax, g, f"prop_{t}", ycol, own=f"for_{t}", logy=True)
            rho, p = spearmanr(g[f"prop_{t}"], g[ycol]) if len(g) >= 5 else (np.nan, np.nan)
            rows.append({"target": t, "run": run, "y": lab, "n_designs": len(g), "rho": rho, "p": p})
            ax.set_title(f"{run}: rho={rho:.2f} (n={len(g)})", fontsize=7)
            ax.tick_params(labelsize=6)
            if j == 0:
                ax.set_ylabel(f"{lab} / well", fontsize=7)
            if i == len(ys) - 1:
                ax.set_xlabel(f"{t} fraction", fontsize=7)
    axes[0, 0].legend(fontsize=6, loc="lower left")
    fig.suptitle(f"{t}: fraction vs total cells and cells of the other lineages, per run. {tag}", fontsize=8)
    fig.tight_layout()
    fig.savefig(out / f"per_run_{t}.png", dpi=150)
    plt.close(fig)
    return rows


def _box(ax, data, title, ylab=None):
    ax.boxplot(data, widths=0.5, showfliers=False, medianprops={"color": "black"})
    for k, v in enumerate(data):
        ax.scatter(np.full(len(v), k + 1) + np.random.uniform(-0.13, 0.13, len(v)), v, s=18,
                   c=COLORS[("measured", "generated")[k]], zorder=3, edgecolors="white", lw=0.3,
                   alpha=0.85)
    ax.set_yscale("log")
    ax.set_xticks([1, 2])
    ax.set_xticklabels([f"Measured\n(n={len(data[0])})", f"Generated\n(n={len(data[1])})"], fontsize=9)
    ax.set_title(title, fontsize=10)
    if ylab:
        ax.set_ylabel(ylab, fontsize=9)
    p = mannwhitneyu(*data).pvalue if min(len(x) for x in data) >= 2 else np.nan
    return np.median(data[1]) / np.median(data[0]), p


def agnostic(w, d, out, tag):
    """Total cells of generated vs measured designs (one point per design, median of its wells):
    per run where both occur (absolute cells per well), and across all designs (fold expansion =
    cells / seeded cells), all harvest days and only designs harvested at day 12-14 like most generated ones."""
    both = [r for r, g in d.groupby("experiment_id") if g.kind.nunique() == 2]
    rows = []
    fig, axes = plt.subplots(1, len(both), figsize=(2.6 * len(both) + 0.6, 4.0), squeeze=False, sharey=True)
    for j, run in enumerate(both):
        g = d[d.experiment_id == run]
        data = [g.loc[g.kind == k, "total_cells"].values for k in ("measured", "generated")]
        ratio, p = _box(axes[0, j], data, run, "Total cells per well" if j == 0 else None)
        rows.append({"comparison": run, "n_measured": len(data[0]), "n_generated": len(data[1]),
                     "median_ratio_generated_vs_measured": ratio, "mann_whitney_p": p})
    fig.tight_layout()
    fig.savefig(out / "agnostic_total_cells.png", dpi=200)
    plt.close(fig)

    early = d.days_of_culture_harvest.between(12, 14)
    fig, axes = plt.subplots(1, 2, figsize=(6.2, 4.0), sharey=True)
    for j, (mask, title) in enumerate(((d.index == d.index, "All designs"),
                                       (early, "Harvested at day 12-14"))):
        g = d[mask]
        data = [g.loc[g.kind == k, "fold_expansion"].values for k in ("measured", "generated")]
        ratio, p = _box(axes[j], data, title, "Fold expansion (cells / seeded cells)" if j == 0 else None)
        rows.append({"comparison": title, "n_measured": len(data[0]), "n_generated": len(data[1]),
                     "median_ratio_generated_vs_measured": ratio, "mann_whitney_p": p})
    fig.tight_layout()
    fig.savefig(out / "agnostic_total_cells_all_designs.png", dpi=200)
    plt.close(fig)
    return pd.DataFrame(rows)


def entropy_plot(d, out, tag):
    rows = []
    for run, g in d.groupby("experiment_id"):
        rho, p = spearmanr(g.entropy, g.total_cells)
        rows.append({"fit": run, "n_designs": len(g), "rho_entropy_vs_total": rho, "p": p})
    fig, ax = plt.subplots(figsize=(6.4, 4.6))
    for kind in ("measured", "generated"):
        s = d[d.kind == kind]
        ax.scatter(s.entropy, s.rel_total, s=24, c=COLORS[kind], alpha=0.85 if kind == "generated" else 0.6,
                   edgecolors="white", lw=0.4, zorder=3 if kind == "generated" else 2)
    for kind in ("measured", "generated"):
        sub = d[d.kind == kind]
        b, lo, hi, p, base = fit_slope(sub, "entropy", "rel_total")
        xs = np.linspace(sub.entropy.min(), sub.entropy.max(), 50)
        ax.plot(xs, base + b * xs, color=COLORS[kind] if kind == "generated" else "0.35", lw=2.2,
                label=f"{kind.capitalize()} designs (n={len(sub)})")
        rows.append({"fit": f"pooled {kind} (run effects)", "n_designs": len(sub),
                     "slope_log2_per_0.1_entropy": b / 10, "ci_low": lo / 10, "ci_high": hi / 10, "p": p})
    ax.axhline(0, color="grey", lw=0.6, ls=":")
    yt = [-6, -4, -2, 0, 2, 4]
    ax.set_yticks(yt)
    ax.set_yticklabels([f"{2.0 ** v:g}x" if v >= 0 else f"1/{2 ** -v:g}" for v in yt], fontsize=8)
    ax.set_ylim(-7.5, 5.5)
    ax.set_xlabel("Composition entropy", fontsize=10)
    ax.set_ylabel("Total cells (vs typical design of the run)", fontsize=10)
    ax.text(0.0, -0.13, "dominated by one cell type", transform=ax.transAxes, ha="left", fontsize=8, color="0.3")
    ax.text(1.0, -0.13, "mixed", transform=ax.transAxes, ha="right", fontsize=8, color="0.3")
    ax.tick_params(axis="x", labelsize=8)
    ax.legend(fontsize=9, frameon=False, loc="lower right")
    fig.tight_layout()
    fig.savefig(out / "entropy_vs_total.png", dpi=200)
    plt.close(fig)
    return pd.DataFrame(rows)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--wells-absolute", required=True, help="wells_absolute.csv from absolute_counts.py")
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--tag", default="")
    a = ap.parse_args()
    np.random.seed(0)
    out = Path(a.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    w = pd.read_csv(a.wells_absolute)
    d = design_table(w)
    d.to_csv(out / "designs_relative_counts.csv", index=False)
    rows = []
    for t in TARGETS:
        rows += per_run(d, t, out, a.tag)
    pd.DataFrame(rows).to_csv(out / "per_run_spearman.csv", index=False)
    slopes = pooled(d, out, a.tag)
    slopes.to_csv(out / "pooled_slopes.csv", index=False)
    forest_continuous(slopes, out)
    for q, fname in ((0.25, "slopes_forest.png"), (0.10, "slopes_forest_top10.png")):
        res = top_vs_rest(d, q)
        res.to_csv(out / fname.replace(".png", ".csv"), index=False)
        forest(res, out, fname)
        print(res.round(3).to_string(index=False))
    print(by_fraction_bin(d, out).round(3).to_string(index=False))
    ag = agnostic(w, d, out, a.tag)
    ag.to_csv(out / "agnostic_total_cells.csv", index=False)
    en = entropy_plot(d, out, a.tag)
    en.to_csv(out / "entropy_vs_total.csv", index=False)
    pd.set_option("display.width", 250)
    print(slopes.round(3).to_string(index=False))
    print(ag.round(3).to_string(index=False))
    print(en.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
