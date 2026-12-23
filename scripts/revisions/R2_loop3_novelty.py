"""Loop 3 generated designs against the best-performing designs already in the training set.

Referee comment: how does the composition of the successful Loop 3 designs compare with the best-performing
designs in the augmented training set? Supplementary Figure 9F shows only the generated recipes, so it does
not show whether they are a novel combination of reagents.

The Loop 3 proposals are 270, 271 (CD14Mono), 272, 273 (CD16Mono) and 274, 275 (Pre-ProB), measured in
LPHO015. The training pool their model saw is stage D2.5 (everything measured up to and including Loop 2.5).
For each target this script answers the question with two comparators, because the referee's sentence admits
both readings:

  nearest        the closest training recipe to the generated design, whatever its performance - this is the
                 "is it a copy of something we already had" question answered for Fig. 4C;
  best performer the training design in the pool with the highest measured fraction of the target cell type -
                 this is the "is it novel with respect to what already worked" question.

For both it reports how many of the fifteen protocol parameters are numerically identical, which reagents
differ and by how much, and where that distance falls among all pairs of training designs. The figure draws
each generated design as log2(dose / dose in the best training performer) across all fifteen parameters, with
reagents switched on or off marked separately, so "the same recipe" would appear as a flat line at zero.

Read-only; writes only to --out-dir.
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
from scipy.spatial.distance import pdist, squareform

REPO = Path(__file__).resolve().parents[2]
PF = REPO / "project_folder"
_d = importlib.util.spec_from_file_location("dd", REPO / "scripts/revisions/R1.2v_design_distances.py")
dd = importlib.util.module_from_spec(_d); _d.loader.exec_module(dd)

log = logging.getLogger("R2-loop3")
POOL = "D2.5"                                   # the training pool the Loop 3 model saw
TARGETS = {"CD14Mono": dict(column="prop_CD14Mono", generated=[270, 271]),
           "CD16Mono": dict(column="prop_CD16Mono", generated=[272, 273]),
           "Pre-ProB": dict(column="prop_preProB", generated=[274, 275])}
SHORT = {"gm-csf_[ng_ml]": "GM-CSF", "tpo_[ng_ml]": "TPO", "sr1_[nm]": "SR1", "um171_[nm]": "UM171",
         "um729_[µm]": "UM729", "scf_[ng_ml]": "SCF", "butyzamide_[nm]": "Butyzamide",
         "retinoic_acid_[µm]": "Retinoic acid", "ldl_[ng_ml]": "LDL", "il3_[ng_ml]": "IL-3",
         "o2_[%]": "O₂", "days_of_culture": "Days of culture", "il7_[ng_ml]": "IL-7",
         "mcsf_[ng_ml]": "M-CSF", "ly_cocktail_[ul/well]": "LY cocktail"}
PALETTE = ["#7f1d24", "#2b4257"]
CAP, EPS = 6.0, 1e-9


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--designs-csv", default=PF / "revisions/R1.1_donors/panel_candidates/all_wells/designs_parameters.csv")
    ap.add_argument("--stage-designs", default=PF / "revisions/R1.2_v_fixed_config/data/checks/stage_designs.csv")
    ap.add_argument("--wells-absolute", default=PF / "revisions/absolute_counts/no_multiplier/wells_absolute.csv")
    ap.add_argument("--out-dir", default=PF / "revisions/R2_loop3_novelty")
    a = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    out = Path(a.out_dir); out.mkdir(parents=True, exist_ok=True)

    P = pd.read_csv(a.designs_csv).set_index("experiment_number")[dd.PARAMS].astype(float).sort_index()
    L = np.log1p(P)
    st = pd.read_csv(a.stage_designs)
    pool = [int(x) for x in st.loc[st[POOL].notna() & (st[POOL] > 0), "design"] if int(x) in P.index]
    log.info(f"training pool {POOL}: {len(pool)} designs")
    Dtr = squareform(pdist(L.loc[pool].values)) ** 2 / L.shape[1]
    pairs = Dtr[np.triu_indices(len(pool), 1)]

    w = pd.read_csv(a.wells_absolute)
    def pooled(d, col):
        g = w[w.experiment_number == d]
        if not len(g):
            return np.nan
        n = g["n_cells_labelled"].values
        return float((g[col].values * n).sum() / n.sum())

    def f3(i, j):
        return float(((L.loc[i] - L.loc[j]) ** 2).mean())

    rows, refs = [], {}
    for tgt, cfg in TARGETS.items():
        col = cfg["column"]
        perf = pd.Series({d: pooled(d, col) for d in pool}).dropna().sort_values(ascending=False)
        best = int(perf.index[0])
        refs[tgt] = best
        log.info(f"\n===== {tgt}: best performers already in the {POOL} training pool =====")
        log.info(pd.DataFrame({"fraction": perf.head(6).round(4),
                               "run": [w.loc[w.experiment_number == d, "experiment_id"].iloc[0]
                                       for d in perf.head(6).index]}).to_string())
        for d in cfg["generated"]:
            gen_perf = pooled(d, col)
            near = int(pd.Series({x: f3(d, x) for x in pool if x != d}).idxmin())
            for kind, comp in [("nearest training recipe", near), ("best training performer", best)]:
                dist = f3(d, comp)
                rows.append({
                    "target": tgt, "design": d, "comparator_kind": kind, "comparator": comp,
                    "generated_fraction": gen_perf, "comparator_fraction": pooled(comp, col),
                    "n_params_identical": int(np.isclose(P.loc[d], P.loc[comp]).sum()),
                    "fig3b_distance": dist,
                    "percentile_of_training_pairs": float(100 * (pairs < dist).mean()),
                    "params_differing": "; ".join(
                        f"{SHORT[p]} {P.loc[d, p]:g} vs {P.loc[comp, p]:g}"
                        for p in dd.PARAMS if not np.isclose(P.loc[d, p], P.loc[comp, p]))})
    t = pd.DataFrame(rows)
    t.to_csv(out / "loop3_vs_training.csv", index=False)
    pd.set_option("display.width", 250)
    log.info("\n" + t.drop(columns="params_differing").round(4).to_string(index=False))
    log.info("\ndifferences from each comparator:")
    for _, r in t.iterrows():
        log.info(f"  {r.design} vs {r.comparator} ({r.comparator_kind}): {r.params_differing}")

    # ---------------------------------------------------------------- figure
    fig, axes = plt.subplots(1, 3, figsize=(16.5, 5.2), sharey=True)
    for ax, (tgt, cfg) in zip(axes, TARGETS.items()):
        ref = refs[tgt]
        designs = cfg["generated"]
        xs = np.arange(len(dd.PARAMS))
        wdt = .8 / len(designs)
        for k, d in enumerate(designs):
            off = (k - (len(designs) - 1) / 2) * wdt
            for i, p in enumerate(dd.PARAMS):
                x_, y_ = float(P.loc[d, p]), float(P.loc[ref, p])
                c = PALETTE[k % len(PALETTE)]
                if x_ <= EPS and y_ <= EPS:
                    continue
                if y_ <= EPS:
                    ax.bar(i + off, CAP, wdt, color=c, edgecolor="k", lw=.4, hatch="///")
                    ax.text(i + off, CAP + .2, "+", ha="center", va="bottom", fontsize=8, color=c)
                elif x_ <= EPS:
                    ax.bar(i + off, -CAP, wdt, color=c, edgecolor="k", lw=.4, hatch="///")
                    ax.text(i + off, -CAP - .2, "−", ha="center", va="top", fontsize=9, color=c)
                else:
                    r = np.log2(x_ / y_)
                    ax.bar(i + off, r, wdt, color=c, edgecolor="k", lw=.4)
                    if abs(r) < 1e-9:
                        ax.plot([i + off], [0], marker="o", ms=2.6, color=c)
        ax.axhline(0, color="k", lw=.9)
        for y in (-2, -1, 1, 2):
            ax.axhline(y, color="0.85", lw=.6, ls=":", zorder=0)
        ax.set_ylim(-CAP - 1.1, CAP + 1.1)
        ax.set_xticks(xs)
        ax.set_xticklabels([SHORT[p] for p in dd.PARAMS], rotation=90, fontsize=7.5)
        for p, tick in zip(dd.PARAMS, ax.get_xticklabels()):
            if max(float(P.loc[ref, p]), *(float(P.loc[d, p]) for d in designs)) <= EPS:
                tick.set_color("0.7")
        hs = [Patch(facecolor=PALETTE[k % len(PALETTE)], edgecolor="k", lw=.4,
                    label=f"Des. {d} ({int(np.isclose(P.loc[d], P.loc[ref]).sum())}/15 identical)")
              for k, d in enumerate(designs)]
        ax.legend(handles=hs, fontsize=7.5, frameon=False, loc="lower left", bbox_to_anchor=(0, 1.005), ncol=2)
        ax.set_title(f"{tgt} — vs design {ref}, the best {tgt} performer in the pool", fontsize=9.5,
                     loc="left", pad=20)
        ax.spines[["top", "right"]].set_visible(False)
    axes[0].set_yticks([-CAP, -4, -2, 0, 2, 4, CAP])
    axes[0].set_yticklabels(["removed", "1/16×", "1/4×", "same", "4×", "16×", "added"],
                            fontsize=8)
    axes[0].set_ylabel("Dose relative to the best training performer (log₂)", fontsize=9)
    fig.suptitle("Loop 3 generated designs against the best-performing designs already in the training set "
                 "(what Supplementary Fig. 9F does not show)", fontsize=11.5)
    fig.tight_layout(rect=(0, 0, 1, .94))
    fig.savefig(out / "loop3_vs_training.png", dpi=220)
    fig.savefig(out / "loop3_vs_training.svg")
    log.info(f"written to {out}")


if __name__ == "__main__":
    main()
