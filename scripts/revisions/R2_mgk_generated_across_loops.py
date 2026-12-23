"""Every Mgk-targeted generated design, across loops: novelty of the recipe against what it achieved.

Referee comment (lines 319-322): the best generated MgkPro design (239) looks like a copy of training design
210 and performs worse, so it is not evident that the method found a novel design that improves yield. 239 is
only one of the Mgk-targeted proposals. This puts all of them side by side:

  Loop 2, MgkPro target (run LPHO014):   239 (exploitative), 240, 248 (exploratory)
  Loop 4, Mgk-Ery target (run LPHO015):  261, 262, 263 (lowest-uncertainty pick of three clusters)

with the same-run reference designs of each run (247 in LPHO014; 276, 277, 279, 280 in LPHO015 - note 279 and
280 are the 210 recipe repeated, and 277 the 205 recipe) and 210 itself in LPHO012.

For each design:
  novelty      distance to the nearest design in the training pool the proposing model saw (Loop 2 proposals
               against the Loop 1 training designs, Loop 4 proposals against the Loop 3 ones), in the
               range-normalised log_max space and in the Fig. 3B metric, with the percentile of that distance
               among all pairs of training designs, and the identity of the nearest design;
  output       Mgk-Ery lineage fraction (MPP_MgkEry, MgKEryPro1, MgKEryPro2, late_MgkPro, EryPro), the mature
               (late_MgkPro) share of it, per well and pooled over all cells of the design as the paper
               reports it, and bead-based absolute numbers per well;
  context      the same quantities for the reference designs measured in the same run, and the ratio of the
               design to the best same-run reference, since fractions are not comparable across runs.

Written for the question "is any generated Mgk design both far from the training recipes and as good as the
literature design in its own run". Read-only; outputs to --out-dir.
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

log = logging.getLogger("R2-mgk")
LINEAGE = ["MPP_MgkEry", "MgKEryPro1", "MgKEryPro2", "late_MgkPro", "EryPro"]
MATURE = "late_MgkPro"
# design -> (loop, training pool column in stage_designs.csv, role)
GENERATED = {239: ("Loop 2", "D1", "MgkPro, exploitative"), 240: ("Loop 2", "D1", "MgkPro, exploratory"),
             248: ("Loop 2", "D1", "MgkPro, exploratory (held out)"),
             261: ("Loop 4", "D3", "Mgk-Ery, cluster 1"), 262: ("Loop 4", "D3", "Mgk-Ery, cluster 3"),
             263: ("Loop 4", "D3", "Mgk-Ery, cluster 5")}
REFERENCE = {210: ("LPHO012", "literature MgkPro design (training)"),
             247: ("LPHO014", "= 205 recipe, same-run reference"),
             276: ("LPHO015", "control, same-run reference"), 277: ("LPHO015", "= 205 recipe"),
             279: ("LPHO015", "= 210 recipe"), 280: ("LPHO015", "= 210 recipe")}
COL = {"Loop 2": "#c1121f", "Loop 4": "#005f73", "reference": "#adb5bd"}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--wells-absolute", default=PF / "revisions/absolute_counts/no_multiplier/wells_absolute.csv")
    ap.add_argument("--designs-csv", default=PF / "revisions/R1.1_donors/panel_candidates/all_wells/designs_parameters.csv")
    ap.add_argument("--stage-designs", default=PF / "revisions/R1.2_v_fixed_config/data/checks/stage_designs.csv")
    ap.add_argument("--out-dir", default=PF / "revisions/R2_mgk_across_loops")
    a = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    out = Path(a.out_dir); out.mkdir(parents=True, exist_ok=True)
    keep = list(GENERATED) + list(REFERENCE)

    w = pd.read_csv(a.wells_absolute)
    w = w[w.experiment_number.isin(keep)].copy()
    missing = sorted(set(keep) - set(w.experiment_number))
    if missing:
        log.warning(f"designs absent from the well table: {missing}")
    w["lineage_prop"] = w[[f"prop_{c}" for c in LINEAGE]].sum(1)
    w["abs_lineage"] = w[[f"abs_{c}" for c in LINEAGE]].sum(1)
    w["mature_share"] = w[f"prop_{MATURE}"] / w["lineage_prop"].replace(0, np.nan)
    w.to_csv(out / "well_level.csv", index=False)

    def pooled(g, col):      # as the paper reports it: over all cells of the design, not a per-well mean
        n = g["n_cells_labelled"].values
        return float((g[col].values * n).sum() / n.sum())

    rows = []
    for d, g in w.groupby("experiment_number"):
        loop, pool, role = GENERATED.get(d, ("reference", None, REFERENCE.get(d, ("", ""))[1]))
        rows.append({"design": int(d), "loop": loop, "role": role, "run": g.experiment_id.iloc[0],
                     "donor": g.source_id.iloc[0], "n_wells": len(g),
                     "lineage_pooled": pooled(g, "lineage_prop"),
                     "lineage_well_mean": g.lineage_prop.mean(), "lineage_well_sd": g.lineage_prop.std(),
                     "MgkPro_pooled": pooled(g, f"prop_{MATURE}"),
                     "MgkPro_well_mean": g[f"prop_{MATURE}"].mean(),
                     "mature_share": pooled(g, f"prop_{MATURE}") / max(pooled(g, "lineage_prop"), 1e-12),
                     "total_cells_mean": g.total_cells.mean(),
                     "abs_lineage_mean": g.abs_lineage.mean(), "abs_MgkPro_mean": g[f"abs_{MATURE}"].mean()})
    t = pd.DataFrame(rows).set_index("design")
    for c in LINEAGE:
        t[f"prop_{c}"] = w.groupby("experiment_number")[f"prop_{c}"].mean()

    # same-run reference: the best reference design measured in the same run
    best = {}
    for run, g in t[t.loop == "reference"].groupby("run"):
        best[run] = (g.lineage_pooled.idxmax(), g.lineage_pooled.max(), g.MgkPro_pooled.max())
    t["run_reference_design"] = [best.get(r, (np.nan,) * 3)[0] for r in t.run]
    t["run_reference_lineage"] = [best.get(r, (np.nan,) * 3)[1] for r in t.run]
    t["lineage_ratio_vs_run_reference"] = t.lineage_pooled / t.run_reference_lineage
    t["MgkPro_ratio_vs_run_reference"] = t.MgkPro_pooled / [best.get(r, (np.nan,) * 3)[2] for r in t.run]

    # novelty of each generated recipe against the pool its proposing model was trained on
    des = pd.read_csv(a.designs_csv).set_index("experiment_number").sort_index()
    P = des[dd.PARAMS].astype(float)
    L = np.log1p(P)
    F = dd.normalizations(P)["log_max"]
    D = pd.DataFrame(squareform(pdist(F.values)), index=P.index, columns=P.index)
    key = P.round(4).astype(str).agg("|".join, axis=1)
    st = pd.read_csv(a.stage_designs)
    for d in t.index:
        loop, pool, _ = GENERATED.get(d, (None, None, None))
        if pool is None:
            continue
        tr = st.loc[st[pool].notna() & (st[pool] > 0), "design"].astype(int)
        tr = [x for x in tr if x in P.index and x != d and key[x] != key[d]]
        near = int(D.loc[d, tr].idxmin())
        Dtr = squareform(pdist(L.loc[tr].values)) ** 2 / L.shape[1]
        pairs = Dtr[np.triu_indices(len(tr), 1)]
        f3 = float(((L.loc[d] - L.loc[near]) ** 2).mean())
        nn_all = pd.Series({x: float(((L.loc[d] - L.loc[x]) ** 2).mean()) for x in tr}).min()
        t.loc[d, ["training_pool", "n_training_designs", "nearest_training_design",
                  "log_max_nn1", "fig3b_nn1", "fig3b_nn1_percentile_of_training_pairs",
                  "n_params_identical_to_nearest"]] = [
            pool, len(tr), near, float(D.loc[d, tr].min()), nn_all,
            float(100 * (pairs < nn_all).mean()), int(np.isclose(P.loc[d], P.loc[near]).sum())]
    t.to_csv(out / "mgk_designs.csv")

    pd.set_option("display.width", 260)
    show = ["loop", "role", "run", "n_wells", "lineage_pooled", "MgkPro_pooled", "mature_share",
            "lineage_ratio_vs_run_reference", "total_cells_mean", "abs_lineage_mean"]
    log.info("\n" + t[show].round(4).to_string())
    nov = ["loop", "run", "training_pool", "nearest_training_design", "n_params_identical_to_nearest",
           "log_max_nn1", "fig3b_nn1", "fig3b_nn1_percentile_of_training_pairs", "lineage_pooled",
           "lineage_ratio_vs_run_reference"]
    log.info("\nnovelty against the pool the proposing model saw:\n"
             + t.loc[list(GENERATED), nov].round(4).to_string())

    # figure: novelty against output, and lineage composition
    gen = t.loc[list(GENERATED)]
    fig, axes = plt.subplots(1, 3, figsize=(15.5, 4.8))
    ax = axes[0]
    for d, r in gen.iterrows():
        ax.scatter(r.fig3b_nn1_percentile_of_training_pairs, r.lineage_ratio_vs_run_reference, s=90,
                   color=COL[r.loop], edgecolor="k", lw=.5, zorder=3)
        ax.annotate(str(d), (r.fig3b_nn1_percentile_of_training_pairs, r.lineage_ratio_vs_run_reference),
                    (6, 4), textcoords="offset points", fontsize=9)
    ax.axhline(1, color="0.5", ls="--", lw=1)
    ax.text(1, 1.02, "same as the best reference in its own run", fontsize=7, color="0.4")
    ax.set_xlabel("novelty: percentile of the distance to the nearest\ntraining design among training pairs", fontsize=9)
    ax.set_ylabel("Mgk-Ery lineage, relative to the\nbest same-run reference design", fontsize=9)
    ax.set_title("A  novelty against output", fontsize=10)
    for lp in ["Loop 2", "Loop 4"]:
        ax.scatter([], [], color=COL[lp], label=lp)
    ax.legend(fontsize=8, frameon=False)
    ax.spines[["top", "right"]].set_visible(False)

    order = list(GENERATED) + [d for d in REFERENCE if d in t.index]
    xs = np.arange(len(order))
    bottom = np.zeros(len(order))
    for c, cl in zip(LINEAGE, ["#e9d8a6", "#94d2bd", "#0a9396", "#264653", "#ae2012"]):
        v = t.loc[order, f"prop_{c}"].values
        axes[1].bar(xs, v, .62, bottom=bottom, label=c, color=cl, edgecolor="w", lw=.5)
        bottom += v
    axes[1].set_xticks(xs)
    axes[1].set_xticklabels([f"{d}\n{t.loc[d, 'run']}" for d in order], fontsize=7, rotation=90)
    axes[1].set_title("B  Mgk-Ery lineage composition", fontsize=10)
    axes[1].set_ylabel("mean fraction of cells", fontsize=9)
    axes[1].legend(fontsize=7, frameon=False)
    axes[1].spines[["top", "right"]].set_visible(False)

    axes[2].bar(xs, t.loc[order, "abs_lineage_mean"].values, .62,
                color=[COL.get(t.loc[d, "loop"], COL["reference"]) for d in order], edgecolor="k", lw=.4)
    axes[2].set_yscale("log")
    axes[2].set_xticks(xs)
    axes[2].set_xticklabels([f"{d}\n{t.loc[d, 'run']}" for d in order], fontsize=7, rotation=90)
    axes[2].set_title("C  absolute Mgk-Ery cells per well", fontsize=10)
    axes[2].set_ylabel("cells per well (beads)", fontsize=9)
    axes[2].spines[["top", "right"]].set_visible(False)
    fig.suptitle("Mgk-targeted generated designs across loops: how novel is the recipe, and what did it produce",
                 fontsize=12)
    fig.tight_layout()
    fig.savefig(out / "mgk_across_loops.png", dpi=200)
    fig.savefig(out / "mgk_across_loops.svg")
    log.info(f"written to {out}")


if __name__ == "__main__":
    main()
