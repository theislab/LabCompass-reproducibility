"""
Extended variance ladder: model-side sampling noise next to the wet-lab ladder.

Left block, computed on the same 220 replicate-well pairs as the measured rung:
  counting noise   multinomial draws from the design's pooled composition at the well's depth
  synthetic cells  independent generations from the Loop 4 forward model at the same depth
Right block: the measured ladder from reproducibility/full.
"""
import importlib.util
from pathlib import Path
import numpy as np, pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
BASE = REPO / "project_folder/revisions/R1.1_donors"
SYN = BASE / "synthetic_sampling"
FULL = BASE / "reproducibility/full"
OUT = BASE / "figures_paper"

_s = importlib.util.spec_from_file_location("repro", HERE / "R1.1_donor_reproducibility.py")
repro = importlib.util.module_from_spec(_s); _s.loader.exec_module(repro)

MODEL_CATS = ["Counting noise (multinomial)", "Synthetic cells (model sampling)"]
SHORT = {"Counting noise (multinomial)": "Counting\nnoise",
         "Synthetic cells (model sampling)": "Synthetic\ncells",
         "Replicate wells (same design, same run)": "Replicate\nwells",
         "Identical design, same run": "Same design\nsame run",
         "Identical design, different run (pooled vs pooled)": "Diff. run\npooled\u2013pooled",
         "Identical design, different run (single unit vs pooled)": "Diff. run\nunit\u2013pooled"}
COLORS = {**dict(zip(MODEL_CATS, ["#bfc5c7", "#7f9aa3"])),
          **repro.CAT_COLORS}
METRICS = [("jensen_shannon", "Jensen\u2013Shannon divergence"), ("aitchison", "Aitchison distance")]
LOGY = {"jensen_shannon"}


def style():
    sns.set_style("white")
    plt.rcParams.update({"font.size": 9, "axes.titlesize": 10, "axes.labelsize": 9,
                         "xtick.labelsize": 8, "ytick.labelsize": 8, "legend.fontsize": 8,
                         "svg.fonttype": "none", "figure.dpi": 150})


def build(tag):
    suf = "" if tag == "celltype" else "_lineage"
    syn = pd.read_csv(SYN / f"pairwise_distances_synthetic{suf}.csv")
    wet = pd.read_csv(FULL / f"pairwise_distances{suf}.csv")
    syn = syn[syn.source != "measured"]                     # measured rung comes from the wet-lab file
    order = MODEL_CATS + repro.CATEGORIES
    d = pd.concat([syn[["category"] + [m for m, _ in METRICS]],
                   wet[["category"] + [m for m, _ in METRICS]]], ignore_index=True)
    d = d[d.category.isin(order)]
    return d, [c for c in order if c in set(d.category)]


def plot(tag):
    d, order = build(tag)
    n = d.groupby("category").size()
    fig, axes = plt.subplots(1, len(METRICS), figsize=(5.4 * len(METRICS), 3.6))
    for ax, (m, lab) in zip(np.atleast_1d(axes), METRICS):
        sns.boxplot(data=d, x="category", y=m, hue="category", order=order, hue_order=order,
                    palette=COLORS, ax=ax, fliersize=0, width=.62, linewidth=.9, legend=False)
        sns.stripplot(data=d, x="category", y=m, order=order, ax=ax, color="0.25",
                      size=1.4, alpha=.4, jitter=.22)
        ax.set_xticks(range(len(order)))
        ax.set_xticklabels([f"{SHORT[c]}\n(n={n[c]})" for c in order], fontsize=7.2)
        ax.tick_params(axis="x", pad=2)
        ax.set_xlabel(""); ax.set_ylabel(lab)
        if m in LOGY:
            ax.set_yscale("log"); ax.set_ylabel(lab + " (log)")
        ax.axvline(len(MODEL_CATS) - .5, color="0.6", lw=.8, ls=(0, (4, 3)))
        ax.text((len(MODEL_CATS) - 1) / 2, 1.015, "Model sampling", ha="center", va="bottom",
                fontsize=8, transform=ax.get_xaxis_transform())
        ax.text((len(MODEL_CATS) + len(order) - 1) / 2, 1.015, "Measured cultures", ha="center",
                va="bottom", fontsize=8, transform=ax.get_xaxis_transform())
        ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    OUT.mkdir(parents=True, exist_ok=True)
    for ext in ("png", "svg"):
        fig.savefig(OUT / f"ladder_with_model_{tag}.{ext}", dpi=400, bbox_inches="tight")
    plt.close(fig)
    print("wrote", f"ladder_with_model_{tag}")
    print(d.groupby("category")[[m for m, _ in METRICS]].median().reindex(order).round(4).to_string())


if __name__ == "__main__":
    style()
    for t in ("celltype", "lineage"):
        print(f"\n=== {t} ===")
        plot(t)
