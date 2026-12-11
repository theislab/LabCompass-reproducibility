"""R1.2.v - per-design view of the stage trend (designs are not on a common scale, so no pooling).

1. small multiples: one panel per design (own y axis), raw metric by stage, error bars = SD over generation
   seeds; one figure per metric.
2. heatmap: designs x stages, colour = the design's % change from the first stage, one block per metric.
Designs are ordered by distance to the nearest D3 training design (design_distances/ood_holdout.csv).
"""
import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import TwoSlopeNorm

LABEL = {"aitchison": "Aitchison distance", "jensen_shannon": "Jensen-Shannon", "total_variation": "total variation",
         "hellinger": "Hellinger", "symmetric_kl": "symmetric KL",
         "target_fraction_abs_error": "target-fraction error", "ct_energy_distance": "per-cell-type energy distance",
         "ct_marker_w1": "per-cell-type marker W1"}


SHORT = {"aitchison": "Aitchison", "jensen_shannon": "Jensen-Shannon", "total_variation": "total variation",
         "target_fraction_abs_error": "target fraction\n(% points)", "ct_energy_distance": "energy\n(per cell type)",
         "ct_marker_w1": "marker W1\n(per cell type)"}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--eval-dir", required=True)
    ap.add_argument("--arm", default="C")
    ap.add_argument("--ood-csv", required=True)
    ap.add_argument("--stages", default="D1,D2,D2p5,D3")
    ap.add_argument("--panel-metrics", default="aitchison,target_fraction_abs_error,ct_energy_distance")
    ap.add_argument("--heat-metrics", default="aitchison,jensen_shannon,target_fraction_abs_error,"
                                              "ct_energy_distance,ct_marker_w1")
    ap.add_argument("--designs", default=None, help="comma-separated designs to show (default: all)")
    ap.add_argument("--name", default="per_design")
    ap.add_argument("--ood-set", default="LPHO015", help="value of the 'set' column of --ood-csv to use")
    ap.add_argument("--se", action="store_true", help="error bars = standard error (seed_sd / sqrt(n_seeds))")
    ap.add_argument("--err-label", default="SD over generation seeds", help="what the error bars show")
    a = ap.parse_args()
    ev = Path(a.eval_dir)
    stages = a.stages.split(",")
    per = pd.concat([pd.read_csv(ev / "per_design.csv"), pd.read_csv(ev / "semantic" / "per_design_semantic.csv")])
    per = per[(per.arm == a.arm) & per.stage.isin(stages)]
    ood = pd.read_csv(a.ood_csv)
    ood = ood[ood.set == a.ood_set].set_index("design")
    order = ood.sort_values("nn1_D3").index.tolist()
    if a.designs:
        keep = {int(x) for x in a.designs.split(",")}
        order = [d for d in order if d in keep]
    tgt = ood["target"].to_dict()
    xl = [s.replace("p5", ".5") for s in stages]

    for met in a.panel_metrics.split(","):
        sub = per[per.metric == met]
        ds = [d for d in order if d in set(sub.design)]
        if not ds:
            print(f"skip {met}: no rows for these designs")
            continue
        nc = 6
        nr = -(-len(ds) // nc)
        fig, axes = plt.subplots(nr, nc, figsize=(2.6 * nc, 2.2 * nr), squeeze=False)
        for ax, d in zip(axes.flat, ds):
            s = sub[sub.design == d].set_index("stage").reindex(stages)
            ax.errorbar(range(len(stages)), s.value_mean, yerr=(s.seed_sd / np.sqrt(s.n_seeds) if a.se else s.seed_sd).fillna(0), fmt="o-", color="#0a9396",
                        capsize=2, linewidth=1.5, markersize=4)
            ax.set_title(f"{d} ({tgt[d]}), dist {ood.loc[d, 'nn1_D3']:.2f}", fontsize=8)
            ax.set_xticks(range(len(stages)))
            ax.set_xticklabels(xl, fontsize=7)
            ax.tick_params(axis="y", labelsize=7)
        for j in range(len(ds), axes.size):
            axes.flat[j].axis("off")
        fig.suptitle(f"{LABEL.get(met, met)} by training stage, arm {a.arm}, per design "
                     f"(ordered by distance to training data; error bars = {a.err_label})", fontsize=10)
        fig.tight_layout()
        fig.savefig(ev / "figures" / f"{a.name}_{met}.png", dpi=180)
        plt.close(fig)

    hm = a.heat_metrics.split(",")
    rel = []
    for met in hm:
        w = per[per.metric == met].pivot_table(index="design", columns="stage", values="value_mean")[stages]
        if met == "target_fraction_abs_error":   # near-zero baselines make % change meaningless: use points
            rel.append(100 * w.sub(w[stages[0]], axis=0))
        else:
            rel.append(100 * (w.div(w[stages[0]], axis=0) - 1))
    ds = [d for d in order if any(d in r.index for r in rel)]
    M = np.hstack([r.reindex(ds).values for r in rel])
    M_plot = np.clip(M, -100, 100)
    fig, ax = plt.subplots(figsize=(1.0 + 0.5 * M.shape[1], 0.32 * len(ds) + 1.6))
    im = ax.imshow(M_plot, cmap="RdBu_r", norm=TwoSlopeNorm(0, -100, 100), aspect="auto")
    for i in range(M.shape[0]):
        for j in range(M.shape[1]):
            if not np.isnan(M[i, j]) and j % len(stages):
                ax.text(j, i, f"{M[i, j]:.0f}", ha="center", va="center", fontsize=6)
    ax.set_yticks(range(len(ds)))
    ax.set_yticklabels([f"{d} ({tgt[d]}) {ood.loc[d, 'nn1_D3']:.2f}" for d in ds], fontsize=7)
    ax.set_xticks(range(M.shape[1]))
    ax.set_xticklabels(xl * len(hm), fontsize=7)
    for k in range(1, len(hm)):
        ax.axvline(k * len(stages) - 0.5, color="k", linewidth=1)
    for k, met in enumerate(hm):
        lab = SHORT.get(met, LABEL.get(met, met))
        ax.text(k * len(stages) + (len(stages) - 1) / 2, -1.0, lab, ha="center", va="bottom",
                fontsize=8)
    cb = fig.colorbar(im, ax=ax, fraction=0.025, pad=0.01)
    cb.set_label(f"change from {stages[0]} (%; target fraction: % points)",
                 fontsize=8)
    ax.set_title(f"Per-design change by training stage, arm {a.arm} "
                 f"(rows ordered by distance to training data, closest first)", fontsize=9, pad=40)
    fig.tight_layout()
    fig.savefig(ev / "figures" / f"{a.name}_heatmap.png", dpi=180)
    print("wrote", ev / "figures")


if __name__ == "__main__":
    main()
