"""
Figures for the inverse comparison.

(1) Heatmaps of the filtered solutions, ours vs the linear baseline, on a SHARED
    colour scale so the two panels can be read side by side (the first pass used
    per-panel scales and was not comparable).
(2) Analogue redundancy: the measured panel never combines the two MPL agonists
    (butyzamide / TPO), nor the two UM compounds (UM171 / UM729) -- 0 of 103 real
    recipes carries both of either pair. This plots how often each model's solutions
    do, against that measured reference.
"""
import os, sys
from pathlib import Path
import numpy as np, pandas as pd, yaml
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import Normalize
import seaborn as sns

REPO = Path(__file__).resolve().parents[2]
LIN = REPO / "project_folder/revisions/R1.2_heldout/inverse_linear"
POST = LIN / "postprocess"
OUT = LIN / "figures"
TARGETS = ["late_MgkPro", "EryPro"]
PAIRS = [("butyzamide_[nm]", "tpo_[ng_ml]", 5.0, 0.25, "MPL agonists\n(butyzamide / TPO)"),
         ("um171_[nm]", "um729_[µm]", 56.0, 0.075, "UM compounds\n(UM171 / UM729)")]


def protocol_cols():
    with open(REPO / "inverse/loss_guidance/config/annotation/default.yaml") as fb:
        return yaml.safe_load(fb)["protocol_columns"]


def short(c):
    return c.split("_[")[0]


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    cols = protocol_cols()
    meas = pd.read_csv(LIN / "measured_designs.csv")

    # ---------------- (1) shared-scale heatmaps ----------------
    for t in TARGETS:
        data = {}
        for src in ["ours", "linear"]:
            d = pd.read_csv(POST / f"{src}_pass_{t}.csv")
            if src == "linear":
                d = d[d.arm == "guided"]
            d = d.nlargest(min(300, len(d)), f"{t}_prop")
            data[src] = d
        allv = np.log1p(pd.concat([d[cols] for d in data.values()]).astype(float).values)
        vmin, vmax = float(allv.min()), float(allv.max())
        pall = pd.concat([d[f"{t}_prop"] for d in data.values()])
        pnorm = Normalize(float(pall.min()), float(pall.max()))

        for src, d in data.items():
            X = np.log1p(d[cols].astype(float))
            X.columns = [short(c) for c in cols]
            rc = d[f"{t}_prop"].map(lambda x: plt.cm.viridis(pnorm(x)))
            g = sns.clustermap(X, figsize=(5.2, 4.6), row_cluster=len(d) > 1, col_cluster=False,
                               row_colors=rc.values, xticklabels=True, yticklabels=False,
                               vmin=vmin, vmax=vmax, cbar_kws={"label": "log1p(dose)"})
            g.fig.suptitle(f"{src} — {t} — n={len(d)}", y=1.02, fontsize=11)
            g.fig.savefig(OUT / f"shared_{src}_{t}.png", dpi=300, bbox_inches="tight")
            plt.close(g.fig)
            print(f"wrote shared_{src}_{t}.png  (vmin={vmin:.2f} vmax={vmax:.2f}, "
                  f"prop scale {pall.min():.3f}-{pall.max():.3f})", flush=True)

    # ---------------- (2) analogue redundancy ----------------
    def frac_both(d, a, b, ta, tb):
        return 100.0 * ((d[a] > ta) & (d[b] > tb)).mean()

    rec = []
    for a, b, ta, tb, lab in PAIRS:
        rec.append(dict(pair=lab, group="measured\n(103 real recipes)",
                        pct=frac_both(meas, a, b, ta, tb), n=len(meas)))
        for t in TARGETS:
            for src in ["ours", "linear"]:
                d = pd.read_csv(POST / f"{src}_pass_{t}.csv")
                if src == "linear":
                    d = d[d.arm == "guided"]
                rec.append(dict(pair=lab, group=f"{src}\n{t}",
                                pct=frac_both(d, a, b, ta, tb), n=len(d)))
    R = pd.DataFrame(rec)
    R.to_csv(OUT / "analogue_redundancy.csv", index=False)

    order = ["measured\n(103 real recipes)", "ours\nlate_MgkPro", "linear\nlate_MgkPro",
             "ours\nEryPro", "linear\nEryPro"]
    colors = {"measured": "0.35", "ours": "#2b6cb0", "linear": "#c05621"}
    fig, axes = plt.subplots(1, 2, figsize=(9.5, 3.6), sharey=True)
    for ax, (_, _, _, _, lab) in zip(axes, PAIRS):
        s = R[R.pair == lab].set_index("group").loc[order]
        ax.bar(range(len(s)), s.pct.values,
               color=[colors[g.split("\n")[0]] for g in s.index])
        ax.set_xticks(range(len(s)))
        ax.set_xticklabels(s.index, fontsize=8)
        ax.set_title(lab, fontsize=10)
        ax.spines[["top", "right"]].set_visible(False)
        for i, v in enumerate(s.pct.values):
            ax.text(i, v + 0.08, f"{v:.1f}", ha="center", fontsize=8)
    axes[0].set_ylabel("% of recipes containing both")
    fig.tight_layout()
    fig.savefig(OUT / "analogue_redundancy.png", dpi=300, bbox_inches="tight")
    plt.close(fig)
    print("\n=== analogue redundancy (% carrying both) ===")
    print(R.pivot(index="group", columns="pair", values="pct").round(2).to_string(), flush=True)
    print("\nwrote to", OUT, flush=True)


if __name__ == "__main__":
    main()
