"""How different is every generated recipe from the training recipes it was proposed from?

Referee comment (lines 316-322): the generated conditions look like the designs already in the training set -
239 reads as a copy of 210, and the EryPro proposals as copies of 1178 - so the parsimonious reading is that
LabCompass recapitulates training designs rather than proposing novel ones.

This answers it in protocol space only (composition of the recipes; nothing about what they produced). For
each of the 27 generated designs it reports the nearest design in the training pool the proposing model saw
(Loop 2 -> D1, Loop 3 -> D2.5, Loop 4 -> D3) and, conservatively, in the full pool of every design ever
measured (D4):

  n_params_identical   of the 15 protocol parameters, how many are numerically identical to the nearest design
  n_reagents_differ    the same restricted to the 13 reagent doses (O2 and harvest day excluded, since the
                       LPHO015 designs were harvested on a different day by design, not by proposal)
  log_max_nn1          distance in the range-normalised log space used throughout R1.2.v
  fig3b_nn1            the Fig. 3B metric: mean over parameters of squared log1p differences
  percentile           where that distance falls among all pairs of designs inside the training pool, i.e.
                       how it compares with how different two training recipes typically are

A design whose nearest-training distance sits at the bottom of that percentile scale is a near-copy; one in the
middle is as different from the training set as two training designs are from each other. Also writes the full
parameter table of each generated design next to its nearest training design, so every difference is visible.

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
from scipy.spatial.distance import pdist, squareform

REPO = Path(__file__).resolve().parents[2]
PF = REPO / "project_folder"
_d = importlib.util.spec_from_file_location("dd", REPO / "scripts/revisions/R1.2v_design_distances.py")
dd = importlib.util.module_from_spec(_d); _d.loader.exec_module(dd)

log = logging.getLogger("R2-novelty")
# generated design -> (loop, training pool the proposing model saw, target)
POOL = {"Loop 2": "D1", "Loop 3": "D2.5", "Loop 4": "D3"}
REAGENTS = [p for p in dd.PARAMS if p not in ("o2_[%]", "days_of_culture")]
SHORT = {"gm-csf_[ng_ml]": "GM-CSF", "tpo_[ng_ml]": "TPO", "sr1_[nm]": "SR1", "um171_[nm]": "UM171",
         "um729_[µm]": "UM729", "scf_[ng_ml]": "SCF", "butyzamide_[nm]": "Butyzamide",
         "retinoic_acid_[µm]": "RA", "ldl_[ng_ml]": "LDL", "il3_[ng_ml]": "IL-3", "o2_[%]": "O2",
         "days_of_culture": "days", "il7_[ng_ml]": "IL-7", "mcsf_[ng_ml]": "M-CSF",
         "ly_cocktail_[ul/well]": "LY cocktail"}
COL = {"Loop 2": "#c1121f", "Loop 3": "#ee9b00", "Loop 4": "#005f73"}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--designs-csv", default=PF / "revisions/R1.1_donors/panel_candidates/all_wells/designs_parameters.csv")
    ap.add_argument("--stage-designs", default=PF / "revisions/R1.2_v_fixed_config/data/checks/stage_designs.csv")
    ap.add_argument("--accounting", default=PF / "revisions/loop_accounting/loop_accounting.xlsx")
    ap.add_argument("--out-dir", default=PF / "revisions/R2_generated_novelty")
    a = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    out = Path(a.out_dir); out.mkdir(parents=True, exist_ok=True)

    acc = pd.read_excel(a.accounting, sheet_name="All designs")
    gen = acc[acc["selection category"].str.contains("Generated", case=False, na=False)].copy()
    gen = gen[["design", "loop", "run (experiment_id)", "selection category", "target"]]
    gen.columns = ["design", "loop", "run", "category", "target"]
    gen["strategy"] = np.where(gen.category.str.contains("exploitative|lowest uncertainty"), "exploit", "explore")
    gen = gen.set_index("design").sort_index()
    log.info(f"{len(gen)} generated designs: {sorted(gen.index)}")

    des = pd.read_csv(a.designs_csv).set_index("experiment_number").sort_index()
    P = des[dd.PARAMS].astype(float)
    L = np.log1p(P)
    F = dd.normalizations(P)["log_max"]
    Dlm = pd.DataFrame(squareform(pdist(F.values)), index=P.index, columns=P.index)
    key = P.round(4).astype(str).agg("|".join, axis=1)   # exact duplicate recipes
    st = pd.read_csv(a.stage_designs)

    def pool_members(col, d):
        tr = st.loc[st[col].notna() & (st[col] > 0), "design"].astype(int)
        return [x for x in tr if x in P.index and x != d and key[x] != key[d]]

    def fig3b(i, j):
        return float(((L.loc[i] - L.loc[j]) ** 2).mean())

    rows, wide = [], []
    for d, g in gen.iterrows():
        rec = {"design": d, "loop": g.loop, "run": g.run, "target": g.target, "strategy": g.strategy}
        for tag, col in [("", POOL[g.loop]), ("_allD4", "D4")]:
            tr = pool_members(col, d)
            Dtr = squareform(pdist(L.loc[tr].values)) ** 2 / L.shape[1]
            pairs = Dtr[np.triu_indices(len(tr), 1)]
            f3 = pd.Series({x: fig3b(d, x) for x in tr})
            near = int(f3.idxmin())                        # nearest in the published metric
            near_lm = int(Dlm.loc[d, tr].idxmin())
            ident = np.isclose(P.loc[d], P.loc[near])
            rec.update({f"pool{tag}": col, f"n_pool{tag}": len(tr), f"nearest{tag}": near,
                        f"nearest_logmax{tag}": near_lm, f"fig3b_nn1{tag}": f3.min(),
                        f"log_max_nn1{tag}": float(Dlm.loc[d, tr].min()),
                        f"percentile{tag}": float(100 * (pairs < f3.min()).mean()),
                        f"median_training_pair{tag}": float(np.median(pairs)),
                        f"n_params_identical{tag}": int(ident.sum()),
                        f"n_reagents_differ{tag}": int(sum(not np.isclose(P.loc[d, p], P.loc[near, p])
                                                           for p in REAGENTS)),
                        f"params_differing{tag}": "; ".join(
                            f"{SHORT[p]} {P.loc[d, p]:g} vs {P.loc[near, p]:g}"
                            for p in dd.PARAMS if not np.isclose(P.loc[d, p], P.loc[near, p]))})
        rows.append(rec)
        near = rec["nearest"]
        for p in dd.PARAMS:
            wide.append({"design": d, "loop": g.loop, "target": g.target, "parameter": SHORT[p],
                         "generated": P.loc[d, p], "nearest_training_design": near,
                         "nearest_training_value": P.loc[near, p],
                         "identical": bool(np.isclose(P.loc[d, p], P.loc[near, p]))})
    t = pd.DataFrame(rows).set_index("design")
    t.to_csv(out / "generated_recipe_novelty.csv")
    pd.DataFrame(wide).to_csv(out / "generated_vs_nearest_parameters.csv", index=False)

    pd.set_option("display.width", 250)
    show = ["loop", "target", "strategy", "pool", "nearest", "n_params_identical", "n_reagents_differ",
            "fig3b_nn1", "percentile", "nearest_allD4", "n_params_identical_allD4", "percentile_allD4"]
    log.info("\nnearest training recipe, per generated design:\n" + t[show].round(3).to_string())
    log.info("\nmedian over generated designs: params identical %.1f/15, percentile %.1f"
             % (t.n_params_identical.median(), t.percentile.median()))
    log.info("\nnear-copies (nearest-training distance below the 1st percentile of training pairs): %s"
             % sorted(t.index[t.percentile < 1]))
    log.info("\ndifferences from the nearest training design:\n"
             + t[["nearest", "params_differing"]].to_string())

    # ---------------------------------------------------------------- figure
    order = t.sort_values("percentile").index
    fig = plt.figure(figsize=(15.5, 8.6))
    gs = fig.add_gridspec(2, 1, height_ratios=[1, 1.35], hspace=.45)

    ax = fig.add_subplot(gs[0])
    xs = np.arange(len(order))
    ax.bar(xs, t.loc[order, "percentile"], .66, color=[COL[t.loc[d, "loop"]] for d in order],
           edgecolor="k", lw=.4)
    for q, lab in [(1, "1st pct: near-copy of a training recipe"), (50, "50th pct: as different from the training set\nas two training recipes are from each other")]:
        ax.axhline(q, color="0.45", ls="--", lw=1)
        ax.text(len(order) - .4, q + 1.2, lab, fontsize=7, color="0.35", ha="right", va="bottom")
    for i, d in enumerate(order):
        ax.annotate(f"{t.loc[d, 'nearest']}", (i, t.loc[d, "percentile"]), (0, 2.5),
                    textcoords="offset points", ha="center", fontsize=6.5, color="0.3")
    ax.set_xticks(xs)
    ax.set_xticklabels([f"{d}\n{t.loc[d, 'target']}" for d in order], fontsize=7)
    ax.set_ylabel("distance to the nearest training recipe,\nas a percentile of training-pair distances", fontsize=9)
    ax.set_title("A  Novelty of each generated recipe against the training pool its model saw "
                 "(number above the bar = nearest training design)", fontsize=10, loc="left")
    for lp in COL:
        ax.scatter([], [], color=COL[lp], label=lp)
    ax.legend(fontsize=8, frameon=False, ncol=3, loc="upper left")
    ax.spines[["top", "right"]].set_visible(False)

    ax = fig.add_subplot(gs[1])
    M = np.zeros((len(dd.PARAMS), len(order)))
    for j, d in enumerate(order):
        near = t.loc[d, "nearest"]
        M[:, j] = (L.loc[d, dd.PARAMS].values - L.loc[near, dd.PARAMS].values)
    v = np.abs(M).max()
    im = ax.imshow(M, aspect="auto", cmap="RdBu_r", vmin=-v, vmax=v)
    ax.set_yticks(range(len(dd.PARAMS)))
    ax.set_yticklabels([SHORT[p] for p in dd.PARAMS], fontsize=8)
    ax.set_xticks(xs)
    ax.set_xticklabels([f"{d}\nvs {t.loc[d, 'nearest']}" for d in order], fontsize=7)
    for j, d in enumerate(order):
        for i, p in enumerate(dd.PARAMS):
            if np.isclose(M[i, j], 0):
                ax.text(j, i, "=", ha="center", va="center", fontsize=6, color="0.55")
    fig.colorbar(im, ax=ax, pad=.01, fraction=.02).set_label("log1p(generated) - log1p(nearest training)", fontsize=8)
    ax.set_title("B  Where each generated recipe differs from its nearest training recipe "
                 "(= means the two are numerically identical for that parameter)", fontsize=10, loc="left")
    fig.suptitle("Generated recipes against the training recipes they came from: protocol composition only",
                 fontsize=12)
    fig.savefig(out / "generated_recipe_novelty.png", dpi=200, bbox_inches="tight")
    fig.savefig(out / "generated_recipe_novelty.svg", bbox_inches="tight")
    log.info(f"written to {out}")


if __name__ == "__main__":
    main()
