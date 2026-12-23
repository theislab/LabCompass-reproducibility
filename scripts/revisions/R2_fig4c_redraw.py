"""Replacement for Fig. 4C: generated recipes as the difference from their reference, not as absolute doses.

Referee comment (lines 316-322): looking at Fig. 4C, the generated designs appear to be the reference design
over again. Three features of that panel invite the reading:

  * the y axis is log-scale absolute dose, so a 1.6-fold change in SR1 is 0.3 units of bar height;
  * a reagent that was added or removed appears only as a missing bar;
  * four of the fifteen protocol parameters are not drawn at all - including days of culture, where the
    EryPro designs (day 14, or day 12 in Loop 4) differ from reference 1178 (day 21) by a week of culture.

This redraws it as log2(generated / reference) for all fifteen parameters, so "identical to the reference" is
a flat line at zero and every difference is visible at the scale it actually has. Reagents switched on or off
have no ratio: they are drawn as capped, hatched bars and labelled "+" (added) or "-" (removed). Each panel
carries, per design, how many of the fifteen parameters are numerically identical to the reference.

Sets drawn (see --sets): the two the referee names, Loop 2 MgkPro against 210 and Loop 2 EryPro against 1178,
and the Loop 4 proposals against the same two references.

Read-only; writes only to --out-dir. Companion to R2_generated_recipe_novelty.py, which quantifies the same
differences against each design's nearest training recipe rather than against a chosen reference.
"""
import argparse
import importlib.util
import logging
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Patch
import pandas as pd

REPO = Path(__file__).resolve().parents[2]
PF = REPO / "project_folder"
_d = importlib.util.spec_from_file_location("dd", REPO / "scripts/revisions/R1.2v_design_distances.py")
dd = importlib.util.module_from_spec(_d); _d.loader.exec_module(dd)

log = logging.getLogger("R2-fig4c")
SHORT = {"gm-csf_[ng_ml]": "GM-CSF", "tpo_[ng_ml]": "TPO", "sr1_[nm]": "SR1", "um171_[nm]": "UM171",
         "um729_[µm]": "UM729", "scf_[ng_ml]": "SCF", "butyzamide_[nm]": "Butyzamide",
         "retinoic_acid_[µm]": "Retinoic acid", "ldl_[ng_ml]": "LDL", "il3_[ng_ml]": "IL-3",
         "o2_[%]": "O₂", "days_of_culture": "Days of culture", "il7_[ng_ml]": "IL-7",
         "mcsf_[ng_ml]": "M-CSF", "ly_cocktail_[ul/well]": "LY cocktail"}
SETS = {
    "MgkPro_loop2": ("Loop 2, MgkPro target — reference 210", 210, [239, 240, 248]),
    "EryPro_loop2": ("Loop 2, EryPro target — reference 1178", 1178, [241, 242, 249]),
    "MgkEry_loop4": ("Loop 4, Mgk-Ery target — reference 210", 210, [261, 262, 263]),
    "EryPro_loop4": ("Loop 4, EryPro target — reference 1178", 1178, [264, 265, 266]),
}
PALETTE = ["#7f1d24", "#d98c8c", "#2b4257"]
CAP = 6.0          # log2 units at which added/removed bars are drawn
ANNOTATE = ["days_of_culture", "o2_[%]"]   # a ratio understates these: give the values instead
EPS = 1e-9


def panel(ax, title, ref, designs, P, params):
    n = len(designs)
    xs = np.arange(len(params))
    w = .8 / n
    for k, d in enumerate(designs):
        off = (k - (n - 1) / 2) * w
        for i, p in enumerate(params):
            a, b = float(P.loc[d, p]), float(P.loc[ref, p])
            col = PALETTE[k % len(PALETTE)]
            if a <= EPS and b <= EPS:
                continue                                        # absent from both recipes
            if b <= EPS:                                        # reagent added by the proposal
                ax.bar(i + off, CAP, w, color=col, edgecolor="k", lw=.4, hatch="///", zorder=2)
                ax.text(i + off, CAP + .25, "+", ha="center", va="bottom", fontsize=8, color=col)
            elif a <= EPS:                                      # reagent removed by the proposal
                ax.bar(i + off, -CAP, w, color=col, edgecolor="k", lw=.4, hatch="///", zorder=2)
                ax.text(i + off, -CAP - .25, "−", ha="center", va="top", fontsize=9, color=col)
            else:
                r = np.log2(a / b)
                ax.bar(i + off, r, w, color=col, edgecolor="k", lw=.4, zorder=2)
                if abs(r) < 1e-9:                               # numerically identical to the reference
                    ax.plot([i + off], [0], marker="o", ms=2.6, color=col, zorder=3)
    # a ratio understates a change in harvest day or O2, so give those as values
    note = "   \u00b7   ".join(
        f"{SHORT[p]}  {' / '.join(f'{P.loc[d, p]:g}' for d in designs)}  vs {P.loc[ref, p]:g} (ref.)"
        for p in ANNOTATE)
    ax.text(len(params) - .45, -CAP - 1.55, note, ha="right", va="bottom", fontsize=7, color="0.25")
    ax.axhline(0, color="k", lw=.9)
    for y in (-2, -1, 1, 2):
        ax.axhline(y, color="0.85", lw=.6, ls=":", zorder=0)
    ax.set_ylim(-CAP - 2.0, CAP + 1.1)
    ax.set_yticks([-CAP, -4, -2, 0, 2, 4, CAP])
    ax.set_yticklabels(["removed", "1/16×", "1/4×", "same", "4×", "16×", "added"], fontsize=7.5)
    ax.set_xticks(xs)
    ax.set_xticklabels([SHORT[p] for p in params], rotation=90, fontsize=7.5)
    for p, tick in zip(params, ax.get_xticklabels()):
        if max(float(P.loc[ref, p]), *(float(P.loc[d, p]) for d in designs)) <= EPS:
            tick.set_color("0.7")
    ax.set_xlim(-.6, len(params) - .4)
    ax.set_title(title, fontsize=9.5, loc="left", pad=22)
    ax.spines[["top", "right"]].set_visible(False)
    handles = []
    for k, d in enumerate(designs):
        ident = int(np.isclose(P.loc[d, params].astype(float), P.loc[ref, params].astype(float)).sum())
        handles.append(Patch(facecolor=PALETTE[k % len(PALETTE)], edgecolor="k", lw=.4,
                             label=f"Des. {d}  ({ident}/{len(params)} identical)"))
    ax.legend(handles=handles, fontsize=7.5, frameon=False, ncol=3, handlelength=1.0,
              columnspacing=1.4, loc="lower right", bbox_to_anchor=(1, 1.005))
    return handles


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--designs-csv", default=PF / "revisions/R1.1_donors/panel_candidates/all_wells/designs_parameters.csv")
    ap.add_argument("--sets", nargs="+", default=list(SETS))
    ap.add_argument("--out-dir", default=PF / "revisions/R2_fig4c_redraw")
    a = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    out = Path(a.out_dir); out.mkdir(parents=True, exist_ok=True)

    P = pd.read_csv(a.designs_csv).set_index("experiment_number")[dd.PARAMS].astype(float).sort_index()
    params = dd.PARAMS                                           # all fifteen, in the paper's order

    rows = []
    for name in a.sets:
        title, ref, designs = SETS[name]
        for d in designs:
            for p in params:
                av, bv = float(P.loc[d, p]), float(P.loc[ref, p])
                rows.append({"set": name, "reference": ref, "design": d, "parameter": SHORT[p],
                             "generated": av, "reference_value": bv,
                             "status": "absent from both" if av <= EPS and bv <= EPS else
                                       "added" if bv <= EPS else "removed" if av <= EPS else
                                       "identical" if np.isclose(av, bv) else "changed",
                             "log2_ratio": np.nan if av <= EPS or bv <= EPS else np.log2(av / bv)})
    tab = pd.DataFrame(rows)
    tab.to_csv(out / "fig4c_differences.csv", index=False)
    s = tab[tab.status != "absent from both"].groupby(["set", "design"]).status.value_counts().unstack(fill_value=0)
    log.info("\nparameters by status, out of the 15:\n" + s.to_string())
    log.info("\nlargest changes per design:\n" + tab[tab.status == "changed"].assign(
        absl=lambda x: x.log2_ratio.abs()).sort_values("absl", ascending=False)
        .groupby("design").head(3)[["design", "parameter", "generated", "reference_value", "log2_ratio"]]
        .round(2).to_string(index=False))

    nset = len(a.sets)
    ncol = 2 if nset > 1 else 1
    nrow = int(np.ceil(nset / ncol))
    fig, axes = plt.subplots(nrow, ncol, figsize=(7.2 * ncol, 4.5 * nrow), squeeze=False)
    for ax, name in zip(axes.ravel(), a.sets):
        title, ref, designs = SETS[name]
        panel(ax, title, ref, designs, P, params)
    for ax in axes.ravel()[nset:]:
        ax.axis("off")
    fig.supylabel("Dose relative to the reference design (log₂)", fontsize=10)
    fig.suptitle("Generated designs against their reference: what the recipe actually changes\n"
                 "hatched bars = reagent switched on (+) or off (−); dot on the zero line = identical dose",
                 fontsize=11)
    fig.tight_layout(rect=(.02, 0, 1, .95))
    fig.savefig(out / "fig4c_redraw.png", dpi=250)
    fig.savefig(out / "fig4c_redraw.svg")
    log.info(f"written to {out}")


if __name__ == "__main__":
    main()
