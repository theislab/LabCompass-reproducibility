"""Absolute cell numbers of the target populations (referee point on marker-derived labels / enrichment by loss).

A rising labelled fraction does not by itself show that more target cells were produced: it can rise because
other cells are lost. Using the bead counts recorded for every well, this computes absolute cell numbers and
asks, within each run (absolute numbers are not comparable across runs):
  1. absolute target cells of the generated designs vs the base / control designs measured alongside them;
  2. total cells of the same designs (did the rest of the culture collapse?);
  3. Loop 0 screen: within each run, is a higher target fraction associated with fewer total cells?

Absolute numbers (PROVISIONAL, formula to be confirmed with the lab):
    cells per well = cell_counts / count_beads * total_count_beads * 2 ** absolute_number_multiplier_[2^n]
`--no-multiplier` drops the 2^n factor (sensitivity analysis). Fractions are the classifier labels per well
from the R1.1 labelling (wells_composition_all.csv). Reads only small tables; writes only to --out-dir.
"""

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import mannwhitneyu, spearmanr

MULT = "absolute_number_multiplier_[2^n]"
# target named in the selection category -> classifier label(s)
TARGET_LABELS = {"MgkPro": ["late_MgkPro"], "EryPro": ["EryPro"], "pHSC": ["HSCs"], "Pre-ProB": ["preProB"],
                 "CD16Mono": ["CD16Mono"], "CD14Mono": ["CD14Mono"], "Mgk-Ery": ["late_MgkPro", "EryPro"]}
# comparators measured in the same run as the generated designs
COMPARATORS = {
    "LPHO014": {"247": "base 247"},
    "LPHO015": {"277": "247 formulation (d14)", "279": "210 Sakurai (MgkPro ctrl)", "276": "247 (d12)",
                "278": "247 (d20)", "280": "m3a"},
}
SCREEN_TARGETS = ["EryPro", "late_MgkPro", "HSCs", "preProB", "CD16Mono", "CD14Mono"]


def target_of(category: str) -> str | None:
    if not isinstance(category, str) or not category.startswith("Generated"):
        return None
    for t in sorted(TARGET_LABELS, key=len, reverse=True):
        if f"{t} target" in category:
            return t
    return None


def load(wells_csv, crosswalk, use_multiplier):
    w = pd.read_csv(wells_csv)
    d = pd.read_excel(crosswalk, sheet_name="Designs")[["design", "loop", "selection category"]]
    w = w.merge(d, left_on="experiment_number", right_on="design", how="left")
    w["excluded"] = ""
    w.loc[w.count_beads <= 0, "excluded"] = "no beads"
    w["total_cells"] = w.cell_counts / w.count_beads.where(w.count_beads > 0) * w.total_count_beads
    if use_multiplier:
        w["total_cells"] *= 2.0 ** w[MULT]
    for c in [c for c in w.columns if c.startswith("prop_")]:
        w["abs_" + c[5:]] = w.total_cells * w[c]
    w["target"] = w["selection category"].map(target_of)
    return w


def comparison_table(w):
    """Per generated design: median absolute target cells, total cells and target fraction, vs each comparator."""
    rows = []
    for run, comps in COMPARATORS.items():
        g = w[(w.experiment_id == run) & (w.excluded == "")]
        gen = g[g.target.notna()]
        for (design, target), gd in gen.groupby(["experiment_number", "target"]):
            for label in TARGET_LABELS[target]:
                for cdesign, cname in comps.items():
                    cd = g[g.experiment_number.astype(str) == cdesign]
                    if cd.empty:
                        continue
                    row = {"run": run, "design": design, "target": target, "label": label,
                           "comparator": f"{cdesign} ({cname})", "n_wells": len(gd), "n_wells_comp": len(cd)}
                    for q, col in (("abs", f"abs_{label}"), ("total", "total_cells"), ("frac", f"prop_{label}")):
                        a, b = gd[col].median(), cd[col].median()
                        row[f"{q}_design"], row[f"{q}_comp"] = a, b
                        row[f"{q}_fold"] = a / b if b > 0 else np.inf
                        if len(gd) >= 3 and len(cd) >= 3:
                            row[f"{q}_p"] = mannwhitneyu(gd[col], cd[col], alternative="two-sided").pvalue
                    rows.append(row)
    return pd.DataFrame(rows)


def classify(t):
    """What drives the fraction change of each design vs its main comparator."""
    out = []
    for _, r in t.iterrows():
        if r.frac_fold > 1 and r.abs_fold > 1:
            out.append("more target cells")
        elif r.frac_fold > 1 and r.abs_fold <= 1:
            out.append("enriched by loss of other cells")
        elif r.frac_fold <= 1 and r.abs_fold > 1:
            out.append("more target cells, diluted")
        else:
            out.append("fewer target cells")
    return out


def plot_run(w, run, out, tag):
    g = w[(w.experiment_id == run) & (w.excluded == "")].copy()
    comps = COMPARATORS[run]
    targets = [t for t in TARGET_LABELS if (g.target == t).any()]
    labels = []
    for t in targets:
        labels += [(t, l) for l in TARGET_LABELS[t]]
    fig, axes = plt.subplots(3, len(labels), figsize=(3.2 * len(labels), 9.5), squeeze=False)
    for j, (t, label) in enumerate(labels):
        gen = sorted(g.loc[g.target == t, "experiment_number"].unique())
        order = [str(c) for c in comps if (g.experiment_number.astype(str) == c).any()] + [str(x) for x in gen]
        g["d"] = g.experiment_number.astype(str)
        for i, (col, ylab, log) in enumerate(((f"abs_{label}", f"{label} cells / well", True),
                                              ("total_cells", "total cells / well", True),
                                              (f"prop_{label}", f"{label} fraction", False))):
            ax = axes[i, j]
            data = [g.loc[g.d == d, col].values for d in order]
            ax.boxplot(data, widths=0.6, showfliers=False)
            for k, v in enumerate(data):
                ax.scatter(np.full(len(v), k + 1) + np.random.uniform(-0.15, 0.15, len(v)), v, s=10,
                           color="tab:red" if order[k] not in comps else "grey", zorder=3)
            ax.set_xticks(range(1, len(order) + 1))
            ax.set_xticklabels(order, rotation=90, fontsize=7)
            if log:
                ax.set_yscale("log")
            ax.set_ylabel(ylab, fontsize=8)
            if i == 0:
                ax.set_title(f"{t} target ({label})", fontsize=9)
    fig.suptitle(f"{run}: generated designs (red) vs comparators (grey). {tag}", fontsize=10)
    fig.tight_layout()
    fig.savefig(out / f"absolute_{run}.png", dpi=150)
    plt.close(fig)


def screen_analysis(w, out, tag):
    s = w[w.loop.astype(str).str.startswith("Screen") & (w.excluded == "")]
    rows, runs = [], [r for r, g in s.groupby("experiment_id") if g.experiment_number.nunique() >= 6]
    fig, axes = plt.subplots(len(SCREEN_TARGETS), len(runs), figsize=(2.6 * len(runs), 2.3 * len(SCREEN_TARGETS)),
                             squeeze=False)
    for j, run in enumerate(runs):
        g = s[s.experiment_id == run].groupby("experiment_number")[
            [f"prop_{t}" for t in SCREEN_TARGETS] + [f"abs_{t}" for t in SCREEN_TARGETS] + ["total_cells"]].mean()
        for i, t in enumerate(SCREEN_TARGETS):
            rho, p = spearmanr(g[f"prop_{t}"], g.total_cells)
            rho_abs, _ = spearmanr(g[f"prop_{t}"], g[f"abs_{t}"])
            rows.append({"run": run, "n_designs": len(g), "target": t, "rho_fraction_vs_total": rho, "p": p,
                         "rho_fraction_vs_abs_target": rho_abs})
            ax = axes[i, j]
            ax.scatter(g[f"prop_{t}"], g.total_cells, s=8)
            ax.set_yscale("log")
            ax.set_title(f"{run} {t}\nrho={rho:.2f} (n={len(g)})", fontsize=7)
            ax.tick_params(labelsize=6)
            if j == 0:
                ax.set_ylabel("total cells / well", fontsize=7)
            if i == len(SCREEN_TARGETS) - 1:
                ax.set_xlabel("target fraction", fontsize=7)
    fig.suptitle(f"Loop 0 screen: target fraction vs total cells, per run (designs). {tag}", fontsize=9)
    fig.tight_layout()
    fig.savefig(out / "screen_fraction_vs_total.png", dpi=150)
    plt.close(fig)
    r = pd.DataFrame(rows)
    r.to_csv(out / "screen_fraction_vs_total.csv", index=False)
    summ = r.groupby("target").agg(median_rho=("rho_fraction_vs_total", "median"),
                                   n_runs_negative=("rho_fraction_vs_total", lambda x: int((x < 0).sum())),
                                   n_runs=("rho_fraction_vs_total", "size"),
                                   median_rho_abs=("rho_fraction_vs_abs_target", "median"))
    summ.to_csv(out / "screen_fraction_vs_total_summary.csv")
    return summ


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--wells", required=True, help="wells_composition_all.csv (R1.1 per-well labels + counts)")
    ap.add_argument("--crosswalk", required=True, help="R1.1_design_crosswalk_DRAFT.xlsx")
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--no-multiplier", action="store_true", help="drop the 2^n factor (sensitivity)")
    a = ap.parse_args()
    np.random.seed(0)
    use_mult = not a.no_multiplier
    tag = "cells = events/beads x beads added" + (" x 2^n" if use_mult else " (no 2^n)") + " [provisional]"
    out = Path(a.out_dir) / ("with_multiplier" if use_mult else "no_multiplier")
    out.mkdir(parents=True, exist_ok=True)

    w = load(a.wells, a.crosswalk, use_mult)
    w.drop(columns=[c for c in w.columns if c.startswith("count_") and c != "count_beads"]).to_csv(
        out / "wells_absolute.csv", index=False)

    t = comparison_table(w)
    t["call"] = classify(t)
    t.to_csv(out / "generated_vs_comparators.csv", index=False)
    # main comparator per run: the base design (247) in LPHO014, its d14 formulation (277) in LPHO015
    main_comp = t[t.comparator.str.startswith(("247 ", "277 "))]
    main_comp.to_csv(out / "generated_vs_base.csv", index=False)
    for run in COMPARATORS:
        plot_run(w, run, out, tag)
    summ = screen_analysis(w, out, tag)

    calls = main_comp.groupby("call").size().to_dict()
    report = {"formula": tag, "excluded_wells": w.loc[w.excluded != "", ["experiment_id", "experiment_number",
                                                                         "excluded"]].values.tolist(),
              "generated_vs_base_calls": calls,
              "screen_summary": summ.round(3).reset_index().to_dict(orient="records")}
    json.dump(report, open(out / "summary.json", "w"), indent=2, default=str)
    pd.set_option("display.width", 250)
    cols = ["run", "design", "target", "label", "frac_fold", "abs_fold", "total_fold", "abs_p", "call"]
    print(main_comp[cols].round(3).to_string(index=False))
    print(summ.round(2).to_string())
    print(json.dumps(calls))


if __name__ == "__main__":
    main()
