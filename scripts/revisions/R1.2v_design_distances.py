"""Design-space distance matrices under several normalizations (R1.2.v hold-out construction).

Input: one row per design with the 15 LabCompass protocol parameters (LPHO015 harvest days applied),
as written by R1.1_label_all_wells.py (designs_parameters.csv), and per-well cell-type counts
(wells_composition_all.csv) for a phenotypic reference.

For each normalization, writes the full design x design Euclidean distance matrix and, per design,
the nearest-neighbour distances (1-NN and mean of 3-NN) to the D4 training pool (all designs except
LPHO015), excluding the design itself and designs with identical parameters. Then compares the
normalizations: rank agreement of pairwise distances and of k-NN scores, agreement of tertile bands,
the distances of known near-copy pairs, and correlation with phenotypic (Aitchison composition)
distance. The phenotypic distance is a diagnostic for choosing the metric only, never for selection.
Writes only to --out-dir.
"""

import argparse
import itertools
import json
import logging
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd
from scipy.spatial.distance import pdist, squareform
from scipy.stats import spearmanr

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import seaborn as sns  # noqa: E402
from sklearn.manifold import MDS  # noqa: E402

log = logging.getLogger("R1.2v_dist")

PARAMS = ["gm-csf_[ng_ml]", "tpo_[ng_ml]", "sr1_[nm]", "um171_[nm]", "um729_[µm]",
          "scf_[ng_ml]", "butyzamide_[nm]", "retinoic_acid_[µm]", "ldl_[ng_ml]",
          "il3_[ng_ml]", "o2_[%]", "days_of_culture", "il7_[ng_ml]", "mcsf_[ng_ml]",
          "ly_cocktail_[ul/well]"]
NON_DOSE = ["o2_[%]", "days_of_culture"]
DOSES = [p for p in PARAMS if p not in NON_DOSE]
PROSPECTIVE_RUN = "LPHO015"
KNOWN_PAIRS = [(248, 240), (250, 244), (205, 247), (205, 277), (210, 279)]
K = 3
RUN_COLORS = {"JAR02": "#8d99ae", "LPHO03a": "#adb5bd", "LPHO03b": "#6c757d", "LPHO04": "#495057",
              "LPHO05": "#343a40", "JAR03": "#e9c46a", "LPHO012": "#ae2012", "LPHO014": "#0a9396",
              "LPHO015": "#005f73"}


def minmax(x):
    rng = x.max() - x.min()
    return (x - x.min()) / rng if rng > 0 else x * 0.0


def normalizations(P):
    """Each returns a design x feature matrix; features are comparable within a normalization."""
    L = np.log1p(P)
    out = {}
    out["minmax_raw"] = P.apply(minmax)
    lm = L[DOSES].div(L[DOSES].max().replace(0, 1), axis=1)
    out["log_max"] = pd.concat([lm, P[NON_DOSE].apply(minmax)], axis=1)[PARAMS]
    out["log_minmax"] = L.apply(minmax)
    sd = L.std(ddof=0).replace(0, 1)
    out["zscore_log"] = (L - L.mean()) / sd
    pres = (P[DOSES] > 0).astype(float).add_suffix("__on")
    out["log_max_presence"] = pd.concat([out["log_max"], 0.5 * pres], axis=1)
    return out


def knn_scores(D, pool_mask, identical):
    """1-NN and mean k-NN distance of every design to the pool, excluding self and identical designs."""
    D = D.copy()
    D[identical] = np.inf
    np.fill_diagonal(D, np.inf)
    Dp = D[:, pool_mask]
    s = np.sort(Dp, axis=1)
    return s[:, 0], s[:, :K].mean(1), np.asarray(pool_mask).nonzero()[0][np.argmin(Dp, axis=1)]


def aitchison_matrix(comp, pseudocount=1e-3):
    X = comp.values + pseudocount
    X = X / X.sum(1, keepdims=True)
    clr = np.log(X) - np.log(X).mean(1, keepdims=True)
    return squareform(pdist(clr))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--designs", required=True)
    ap.add_argument("--wells-composition", required=True)
    ap.add_argument("--out-dir", required=True)
    a = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    out = Path(a.out_dir)
    out.mkdir(parents=True, exist_ok=True)

    des = pd.read_csv(a.designs).set_index("experiment_number").sort_index()
    if des.index.duplicated().any():
        raise ValueError(f"duplicated designs: {des.index[des.index.duplicated()].tolist()}")
    P = des[PARAMS].astype(float)
    runs = des["experiment_id"]
    pool = (runs != PROSPECTIVE_RUN).values
    key = P.round(4).astype(str).agg("|".join, axis=1)
    identical = (key.values[:, None] == key.values[None, :])
    log.info(f"{len(P)} designs, {pool.sum()} in the D4 pool, {len(P) - pool.sum()} prospective (LPHO015)")
    log.info(f"parameter ranges:\n{P.agg(['min', 'max']).T}")

    # phenotypic reference: pooled composition per design (counts summed over wells)
    w = pd.read_csv(a.wells_composition)
    cc = [c for c in w.columns if c.startswith("count_") and c[6:] not in ("beads",)]
    cc = [c for c in cc if c not in ("count_beads",)]
    comp = w.groupby("experiment_number")[cc].sum()
    comp = comp.div(comp.sum(1), axis=0).reindex(P.index)
    if comp.isna().any().any():
        raise ValueError(f"designs without composition: {comp.index[comp.isna().any(1)].tolist()}")
    Dphen = aitchison_matrix(comp)
    pd.DataFrame(Dphen, index=P.index, columns=P.index).to_csv(out / "distance_phenotypic_aitchison.csv")
    log.info(f"composition columns: {[c[6:] for c in cc]}")

    norms = normalizations(P)
    iu = np.triu_indices(len(P), 1)
    scores, mats, pair_rows = {}, {}, []
    for name, F in norms.items():
        D = squareform(pdist(F.values))
        mats[name] = D
        pd.DataFrame(D, index=P.index, columns=P.index).to_csv(out / f"distance_{name}.csv")
        nn1, nnk, nn_idx = knn_scores(D, pool, identical)
        scores[name] = pd.DataFrame({"nn1": nn1, f"nn{K}_mean": nnk, "nearest_design": P.index[nn_idx]},
                                    index=P.index)
        med = np.median(D[iu])
        for d1, d2 in KNOWN_PAIRS:
            i, j = P.index.get_loc(d1), P.index.get_loc(d2)
            pct = (D[iu] < D[i, j]).mean() * 100
            pair_rows.append({"normalization": name, "pair": f"{d1}-{d2}", "distance": D[i, j],
                              "distance_over_median": D[i, j] / med, "percentile_all_pairs": pct})

    # --- per-design score table
    tab = des[["experiment_id"]].rename(columns={"experiment_id": "run"})
    tab["in_D4_pool"] = pool
    phen_nn1, _, phen_idx = knn_scores(Dphen, pool, identical)
    for name, s in scores.items():
        tab[f"{name}__nn1"] = s["nn1"]
        tab[f"{name}__nn{K}"] = s[f"nn{K}_mean"]
        tab[f"{name}__nearest"] = s["nearest_design"]
        q = s.loc[pool, f"nn{K}_mean"]
        cuts = q.replace(np.inf, np.nan).quantile([1 / 3, 2 / 3]).values
        tab[f"{name}__band"] = pd.cut(s[f"nn{K}_mean"], [-np.inf, *cuts, np.inf], labels=["near", "medium", "far"])
    tab["phenotypic_nn1"] = phen_nn1
    tab["phenotypic_nearest"] = P.index[phen_idx]
    tab.to_csv(out / "design_scores.csv")
    pd.DataFrame(pair_rows).to_csv(out / "known_pairs.csv", index=False)

    # --- comparisons between normalizations
    names = list(norms)
    rows = []
    for n1, n2 in itertools.combinations(names, 2):
        rp = spearmanr(mats[n1][iu], mats[n2][iu]).statistic
        a1 = tab.loc[pool, f"{n1}__nn{K}"]
        a2 = tab.loc[pool, f"{n2}__nn{K}"]
        rk = spearmanr(a1, a2).statistic
        band = (tab.loc[pool, f"{n1}__band"].astype(str) == tab.loc[pool, f"{n2}__band"].astype(str)).mean()
        rows.append({"a": n1, "b": n2, "spearman_pairwise": rp, f"spearman_nn{K}": rk, "band_agreement": band})
    comp_df = pd.DataFrame(rows)
    comp_df.to_csv(out / "normalization_agreement.csv", index=False)
    phen = []
    for n in names:
        phen.append({"normalization": n,
                     "spearman_pairwise_vs_phenotype": spearmanr(mats[n][iu], Dphen[iu]).statistic,
                     "spearman_nn1_vs_phenotype_nn1": spearmanr(tab.loc[pool, f"{n}__nn1"],
                                                                 tab.loc[pool, "phenotypic_nn1"]).statistic,
                     "nearest_design_same_as_phenotypic": (tab.loc[pool, f"{n}__nearest"]
                                                           == tab.loc[pool, "phenotypic_nearest"]).mean()})
    phen_df = pd.DataFrame(phen)
    phen_df.to_csv(out / "agreement_with_phenotype.csv", index=False)
    log.info(f"\nagreement between normalizations:\n{comp_df.round(3).to_string(index=False)}")
    log.info(f"\nagreement with phenotype:\n{phen_df.round(3).to_string(index=False)}")
    log.info(f"\nknown pairs:\n{pd.DataFrame(pair_rows).round(3).to_string(index=False)}")

    # --- plots
    sns.set_style("white")
    n = len(names)
    fig, axes = plt.subplots(2, n, figsize=(3.4 * n, 6.4))
    pal = [RUN_COLORS.get(r, "#000") for r in runs]
    for k, name in enumerate(names):
        ax = axes[0, k]
        v = tab.loc[pool, f"{name}__nn{K}"]
        ax.hist(v[np.isfinite(v)], bins=30, color="#3a4f6a")
        for c in v.quantile([1 / 3, 2 / 3]):
            ax.axvline(c, color="#ae2012", ls="--", lw=1)
        ax.set_title(name, fontsize=9)
        ax.set_xlabel(f"mean {K}-NN distance to D4 pool", fontsize=8)
        sns.despine(ax=ax)
        emb = MDS(n_components=2, dissimilarity="precomputed", random_state=0,
                  normalized_stress="auto").fit_transform(mats[name])
        ax = axes[1, k]
        ax.scatter(emb[:, 0], emb[:, 1], c=pal, s=12, linewidths=0)
        ax.set_xticks([]); ax.set_yticks([])
        ax.set_title("MDS", fontsize=8)
        sns.despine(ax=ax, left=True, bottom=True)
    handles = [plt.Line2D([], [], marker="o", ls="", color=c, label=r) for r, c in RUN_COLORS.items()]
    fig.legend(handles=handles, loc="lower center", ncol=len(RUN_COLORS), fontsize=7, frameon=False)
    fig.tight_layout(rect=(0, 0.05, 1, 1))
    for ext in ("png", "svg"):
        fig.savefig(out / f"normalizations_overview.{ext}", dpi=300, bbox_inches="tight")
    plt.close(fig)

    order = list(P.sort_values(["days_of_culture"]).index)
    order = list(tab.sort_values(["run"]).index)
    fig, axes = plt.subplots(1, n + 1, figsize=(4 * (n + 1), 4))
    for ax, (name, D) in zip(axes, list(mats.items()) + [("phenotypic_aitchison", Dphen)]):
        idx = [P.index.get_loc(d) for d in order]
        sns.heatmap(D[np.ix_(idx, idx)], ax=ax, cmap="mako_r", xticklabels=False, yticklabels=False, cbar=True)
        ax.set_title(name, fontsize=9)
    fig.tight_layout()
    fig.savefig(out / "distance_heatmaps_by_run.png", dpi=200, bbox_inches="tight")
    plt.close(fig)

    json.dump({"args": vars(a), "params": PARAMS, "doses": DOSES, "non_dose": NON_DOSE, "k": K,
               "n_designs": int(len(P)), "n_pool": int(pool.sum()),
               "normalizations": {
                   "minmax_raw": "raw value, min-max per parameter",
                   "log_max": "doses log1p / max log1p; O2 and days linear min-max",
                   "log_minmax": "log1p then min-max for all parameters",
                   "zscore_log": "log1p then z-score per parameter",
                   "log_max_presence": "log_max plus 0.5 x presence indicator per dose parameter"}},
              open(out / "run_info.json", "w"), indent=2)
    log.info(f"done -> {out}")


if __name__ == "__main__":
    main()
