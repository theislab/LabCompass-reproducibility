"""Fig. 4C for the Loop 3 experiments: generated recipes against the best performer already in the pool.

Referee comment on Supplementary Fig. 9F: the Loop 3 generated designs are only shown against each other,
so the panel cannot say whether they are a novel combination of reagents. Fig. 4C does make that comparison
for Loop 2, by drawing the generated designs next to the training design with the highest fraction of the
target cell type (210 for MgkPro, 1178 for EryPro). This script builds the same panel for Loop 3.

The reference for each target is recomputed here, not hard-coded: the design in the stage-D2.5 training pool
(everything measured up to and including Loop 2.5, which is what the Loop 3 model saw) with the highest
cell-number-weighted fraction of the target type. Note that for two of the three targets that design is
itself a LabCompass Loop 2 proposal, not a screen design.

Two figures, same data:

  loop3_fig4c_published_style   the panel as Fig. 4C draws it - absolute dose on a log1p axis, one bar per
                                design per parameter. Drawn over all fifteen parameters, where the published
                                Fig. 4C omits four of them (days of culture, IL-7, M-CSF, LY cocktail);
                                M-CSF and LY cocktail are non-zero in most Loop 3 recipes, so omitting them
                                would hide real differences.
  loop3_fig4c_relative          the same comparison as log2(generated / reference), where "identical to the
                                reference" is a flat line at zero and a reagent switched on or off is drawn
                                as a capped hatched bar. The log1p axis above compresses fold-changes, which
                                is what invited the referee's reading of Fig. 4C in the first place.

Read-only; writes only to --out-dir. Companion to R2_loop3_novelty.py (same comparison as a table, plus the
nearest-training-recipe comparator) and R2_fig4c_redraw.py (the Loop 2 and Loop 4 sets).
"""
import argparse
import importlib.util
import logging
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import Patch

REPO = Path(__file__).resolve().parents[2]
PF = REPO / "project_folder"
_d = importlib.util.spec_from_file_location("dd", REPO / "scripts/revisions/R1.2v_design_distances.py")
dd = importlib.util.module_from_spec(_d); _d.loader.exec_module(dd)

log = logging.getLogger("R2-loop3-fig4c")
POOL = "D2.5"
TARGETS = {"CD14Mono": dict(column="prop_CD14Mono", generated=[270, 271]),
           "CD16Mono": dict(column="prop_CD16Mono", generated=[272, 273]),
           "Pre-ProB": dict(column="prop_preProB", generated=[274, 275])}
SHORT = {"gm-csf_[ng_ml]": "GM-CSF", "tpo_[ng_ml]": "TPO", "sr1_[nm]": "SR1", "um171_[nm]": "UM171",
         "um729_[µm]": "UM729", "scf_[ng_ml]": "SCF", "butyzamide_[nm]": "Butyzamide",
         "retinoic_acid_[µm]": "Retinoic acid", "ldl_[ng_ml]": "LDL", "il3_[ng_ml]": "IL-3",
         "o2_[%]": "O₂", "days_of_culture": "Days of culture", "il7_[ng_ml]": "IL-7",
         "mcsf_[ng_ml]": "M-CSF", "ly_cocktail_[ul/well]": "LY cocktail"}
UNITS = {"gm-csf_[ng_ml]": "ng/mL", "tpo_[ng_ml]": "ng/mL", "sr1_[nm]": "nM", "um171_[nm]": "nM",
         "um729_[µm]": "µM", "scf_[ng_ml]": "ng/mL", "butyzamide_[nm]": "nM",
         "retinoic_acid_[µm]": "µM", "ldl_[ng_ml]": "ng/mL", "il3_[ng_ml]": "ng/mL",
         "o2_[%]": "%", "days_of_culture": "d", "il7_[ng_ml]": "ng/mL",
         "mcsf_[ng_ml]": "ng/mL", "ly_cocktail_[ul/well]": "µL/well"}
GEN_COLOURS = ["#7f1d24", "#2b4257"]      # the two generated designs, as in Fig. 4C
REF_COLOUR = "#9ec9de"                    # the reference bar, as in Fig. 4C
CAP, EPS = 6.0, 1e-9


# --------------------------------------------------------------------------- panels
def panel_absolute(ax, tgt, ref, ref_frac, designs, fracs, P, params):
    """Fig. 4C as published: absolute dose on a log1p axis, one bar per design per parameter."""
    members = list(designs) + [ref]
    cols = GEN_COLOURS[:len(designs)] + [REF_COLOUR]
    w = .8 / len(members)
    for k, (d, c) in enumerate(zip(members, cols)):
        off = (k - (len(members) - 1) / 2) * w
        vals = [np.log1p(float(P.loc[d, p])) for p in params]
        ax.bar(np.arange(len(params)) + off, vals, w, color=c, edgecolor="k", lw=.35, zorder=2)
    ax.set_xticks(np.arange(len(params)))
    ax.set_xticklabels([f"{SHORT[p]} ({UNITS[p]})" for p in params], rotation=90, fontsize=7.5)
    for p, tick in zip(params, ax.get_xticklabels()):
        if max(float(P.loc[m, p]) for m in members) <= EPS:
            tick.set_color("0.7")
    ax.set_xlim(-.6, len(params) - .4)
    ax.set_ylabel("Parameter value (log-scale)", fontsize=9)
    ax.spines[["top", "right"]].set_visible(False)
    ax.set_title(f"Selected designs — {tgt}", fontsize=10, loc="left", pad=20)
    handles = [Patch(facecolor=c, edgecolor="k", lw=.35,
                     label=(f"Des. {d}  ({fr:.1%})" if d in designs else
                            f"Des. {d}  ({fr:.1%}, best in pool)"))
               for d, c, fr in zip(members, cols, list(fracs) + [ref_frac])]
    ax.legend(handles=handles, fontsize=7.5, frameon=False, ncol=len(members), handlelength=1.0,
              columnspacing=1.3, loc="lower left", bbox_to_anchor=(0, 1.005))


def panel_relative(ax, tgt, ref, designs, P, params):
    """The same comparison as log2(generated / reference)."""
    w = .8 / len(designs)
    for k, d in enumerate(designs):
        off = (k - (len(designs) - 1) / 2) * w
        c = GEN_COLOURS[k % len(GEN_COLOURS)]
        for i, p in enumerate(params):
            a, b = float(P.loc[d, p]), float(P.loc[ref, p])
            if a <= EPS and b <= EPS:
                continue                                    # absent from both recipes
            if b <= EPS:                                    # reagent added by the proposal
                ax.bar(i + off, CAP, w, color=c, edgecolor="k", lw=.4, hatch="///", zorder=2)
                ax.text(i + off, CAP + .2, "+", ha="center", va="bottom", fontsize=8, color=c)
            elif a <= EPS:                                  # reagent removed by the proposal
                ax.bar(i + off, -CAP, w, color=c, edgecolor="k", lw=.4, hatch="///", zorder=2)
                ax.text(i + off, -CAP - .2, "−", ha="center", va="top", fontsize=9, color=c)
            else:
                r = np.log2(a / b)
                ax.bar(i + off, r, w, color=c, edgecolor="k", lw=.4, zorder=2)
                if abs(r) < 1e-9:
                    ax.plot([i + off], [0], marker="o", ms=2.6, color=c, zorder=3)
    ax.axhline(0, color="k", lw=.9)
    for y in (-2, -1, 1, 2):
        ax.axhline(y, color="0.85", lw=.6, ls=":", zorder=0)
    ax.set_ylim(-CAP - 1.1, CAP + 1.1)
    ax.set_xticks(np.arange(len(params)))
    ax.set_xticklabels([SHORT[p] for p in params], rotation=90, fontsize=7.5)
    for p, tick in zip(params, ax.get_xticklabels()):
        if max(float(P.loc[ref, p]), *(float(P.loc[d, p]) for d in designs)) <= EPS:
            tick.set_color("0.7")
    ax.set_xlim(-.6, len(params) - .4)
    ax.spines[["top", "right"]].set_visible(False)
    ax.set_title(f"{tgt} — relative to design {ref}", fontsize=10, loc="left", pad=20)
    hs = [Patch(facecolor=GEN_COLOURS[k % len(GEN_COLOURS)], edgecolor="k", lw=.4,
                label=f"Des. {d} ({int(np.isclose(P.loc[d, params].astype(float), P.loc[ref, params].astype(float)).sum())}/{len(params)} identical)")
          for k, d in enumerate(designs)]
    ax.legend(handles=hs, fontsize=7.5, frameon=False, ncol=2, handlelength=1.0,
              loc="lower left", bbox_to_anchor=(0, 1.005))


# --------------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--designs-csv", default=PF / "revisions/R1.1_donors/panel_candidates/all_wells/designs_parameters.csv")
    ap.add_argument("--stage-designs", default=PF / "revisions/R1.2_v_fixed_config/data/checks/stage_designs.csv")
    ap.add_argument("--wells-absolute", default=PF / "revisions/absolute_counts/no_multiplier/wells_absolute.csv")
    ap.add_argument("--out-dir", default=PF / "revisions/R2_loop3_fig4c")
    a = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    out = Path(a.out_dir); out.mkdir(parents=True, exist_ok=True)
    params = dd.PARAMS                                       # all fifteen, in the paper's order

    P = pd.read_csv(a.designs_csv).set_index("experiment_number")[params].astype(float).sort_index()
    st = pd.read_csv(a.stage_designs)
    pool = [int(x) for x in st.loc[st[POOL].notna() & (st[POOL] > 0), "design"] if int(x) in P.index]
    log.info(f"training pool {POOL}: {len(pool)} designs")

    w = pd.read_csv(a.wells_absolute)
    def pooled(d, col):
        g = w[w.experiment_number == d]
        if not len(g):
            return np.nan
        n = g["n_cells_labelled"].values
        return float((g[col].values * n).sum() / n.sum())

    refs, fracs, rows = {}, {}, []
    for tgt, cfg in TARGETS.items():
        perf = pd.Series({d: pooled(d, cfg["column"]) for d in pool}).dropna().sort_values(ascending=False)
        refs[tgt] = int(perf.index[0])
        fracs[tgt] = float(perf.iloc[0])
        log.info(f"{tgt}: reference = design {refs[tgt]} ({fracs[tgt]:.2%}); "
                 f"runners-up {', '.join(f'{int(d)} ({v:.2%})' for d, v in perf.head(4).items())}")
        for d in cfg["generated"]:
            for p in params:
                av, bv = float(P.loc[d, p]), float(P.loc[refs[tgt], p])
                rows.append({"target": tgt, "design": d, "reference": refs[tgt], "parameter": SHORT[p],
                             "unit": UNITS[p], "generated": av, "reference_value": bv,
                             "status": "absent from both" if av <= EPS and bv <= EPS else
                                       "added" if bv <= EPS else "removed" if av <= EPS else
                                       "identical" if np.isclose(av, bv) else "changed",
                             "log2_ratio": np.nan if av <= EPS or bv <= EPS else np.log2(av / bv)})
    tab = pd.DataFrame(rows)
    tab.to_csv(out / "loop3_fig4c_values.csv", index=False)
    log.info("\nparameters by status, out of the 15:\n" +
             tab[tab.status != "absent from both"].groupby(["target", "design"])
             .status.value_counts().unstack(fill_value=0).to_string())

    # ----------------------------------------------------- figure 1: published style
    fig, axes = plt.subplots(3, 1, figsize=(7.6, 12.6))
    for ax, (tgt, cfg) in zip(axes, TARGETS.items()):
        panel_absolute(ax, tgt, refs[tgt], fracs[tgt], cfg["generated"],
                       [pooled(d, cfg["column"]) for d in cfg["generated"]], P, params)
    fig.suptitle("Loop 3 generated designs and the best-performing design already in the training pool\n"
                 "(Fig. 4C drawn for Loop 3; percentages are the measured fraction of the target cell type)",
                 fontsize=11)
    fig.tight_layout(rect=(0, 0, 1, .96))
    fig.savefig(out / "loop3_fig4c_published_style.png", dpi=250)
    fig.savefig(out / "loop3_fig4c_published_style.svg")

    # ----------------------------------------------------- figure 2: relative style
    fig, axes = plt.subplots(1, 3, figsize=(16.5, 5.4), sharey=True)
    for ax, (tgt, cfg) in zip(axes, TARGETS.items()):
        panel_relative(ax, tgt, refs[tgt], cfg["generated"], P, params)
    axes[0].set_yticks([-CAP, -4, -2, 0, 2, 4, CAP])
    axes[0].set_yticklabels(["removed", "1/16×", "1/4×", "same", "4×", "16×", "added"], fontsize=8)
    axes[0].set_ylabel("Dose relative to the reference design (log₂)", fontsize=9)
    fig.suptitle("The same comparison as a fold-change: what each Loop 3 recipe actually changes\n"
                 "hatched bars = reagent switched on (+) or off (−); dot on the zero line = identical dose",
                 fontsize=11)
    fig.tight_layout(rect=(0, 0, 1, .93))
    fig.savefig(out / "loop3_fig4c_relative.png", dpi=250)
    fig.savefig(out / "loop3_fig4c_relative.svg")
    log.info(f"written to {out}")


if __name__ == "__main__":
    main()
