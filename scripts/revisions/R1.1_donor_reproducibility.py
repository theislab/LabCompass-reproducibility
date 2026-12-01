"""Referee comment R1.1: reproducibility of identical designs across runs and cell sources.

Identical designs (all 15 LabCompass design parameters equal, harvest day included) that
were measured in more than one run give a first estimate of run/donor variability. This
script compares them with the within-run baseline (replicate wells of the same design, and
identical designs measured in the same run).

Steps
  1. Read only the cells of the selected designs from the cumulative dataset.
  2. Label every cell with one classifier (the cell-type TargetPredictionModel), using the
     classifier's own standardisation, so all runs share a single annotation.
  3. Per well: cell-type composition. Per well pair within a group: composition distances
     (Aitchison, total variation, Jensen-Shannon, KL both ways, symmetric KL, Hellinger) and
     distribution distances on the 26 standardised features (energy distance, RBF MMD).
  4. Pair categories: replicate wells; identical design in the same run; identical design in
     different runs (pooled vs pooled, single unit vs pooled).
  5. Tables, a summary per category, per-group between/within ratios with well-bootstrap
     intervals, and figures in the paper's style.

Design overrides (documented in the output README):
  - Run LPHO015 was never used for training. Its harvest day comes from the LPHO015 sample
    sheet; the dataset's days_of_culture there is the recipe's requested duration.
  - Design 280 is excluded from identical-design groups (recorded recipe equals 279, but its
    protocol name and outcome differ; the base medium may differ).

Read-only on all inputs.
"""

import argparse
import json
import logging
import os
from pathlib import Path

import h5py
import matplotlib
import numpy as np
import pandas as pd
import torch
from anndata.io import read_elem
from scipy.special import rel_entr
from sklearn.metrics import pairwise_distances
from sklearn.preprocessing import LabelEncoder

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import seaborn as sns  # noqa: E402

from labcompass.metrics import compute_e_distance  # noqa: E402
from labcompass.models import TargetPredictionModel  # noqa: E402

log = logging.getLogger("R1.1")

# LabCompass protocol_columns (annotation/bloodplus_loop3.yaml)
PARAMS = ["gm-csf_[ng_ml]", "tpo_[ng_ml]", "sr1_[nm]", "um171_[nm]", "um729_[µm]",
          "scf_[ng_ml]", "butyzamide_[nm]", "retinoic_acid_[µm]", "ldl_[ng_ml]",
          "il3_[ng_ml]", "o2_[%]", "days_of_culture", "il7_[ng_ml]", "mcsf_[ng_ml]",
          "ly_cocktail_[ul/well]"]
# annotation/default.yaml scatter_columns, in classifier order
SCATTER = ["FSC - Area", "FSC - Height", "FSC - Width", "SSC - Area", "SSC - Height", "SSC - Width"]
WELL_META = ["experiment_number", "experiment_id", "source_id", "date", "plate", "well_id", "replicate"]
DAYS_OVERRIDE = {}
# 280 ("m3a_14") has the same recorded parameters as 279 ("Sakurai_14") but a different
# protocol name and a clearly different outcome on the same plate; the base medium may
# differ. It is not treated as a replicate of any design.
EXCLUDE_FROM_GROUPS = {280}

# Paper colour map (data_notebooks/loop0/data_analysis/general_analyisis_fig_2.ipynb)
CT_COLORS = {
    "HSCs": "#003049", "earlyMPP": "#023e8a", "MPP": "#005f73", "GMP-Neutro": "#0a9396",
    "GMP_cycling": "#1d3557", "MPP_MgkEry": "#264653", "MgKEryPro1": "#7f908f",
    "MgKEryPro2": "#4a5c6a", "MgkPro": "#3a4f6a", "EosBasMast1": "#6c757d",
    "EosBasMast2": "#780000", "EosBasMast3": "#9d0910", "EryPro": "#af0e18", "MLP": "#c1121f",
    "LMPP-CLP": "#ae2012", "preProB": "#9b2226", "ProB": "#df817a", "Pre-DC1": "#e76f51",
    "Pre-DC2": "#f4a261", "Early_GMP": "#ee9b00", "CD14Mono": "#fdf0d5", "CD16Mono": "#e9d8a6",
    "CyclingPro1": "#669bbc", "CyclingPro2": "#8ecae6",
}
# classifier class names that differ from the paper's annotation names
CT_COLORS.update({"late_MgkPro": CT_COLORS["MgkPro"], "pre_cDC1": CT_COLORS["Pre-DC1"],
                  "pre_cDC2": CT_COLORS["Pre-DC2"]})
FALLBACK = ["#00b4d8", "#48cae4", "#264653", "#8d99ae"]
CATEGORIES = [
    "Replicate wells (same design, same run)",
    "Identical design, same run",
    "Identical design, different run (pooled vs pooled)",
    "Identical design, different run (single unit vs pooled)",
]
CAT_SHORT = ["Replicate\nwells", "Identical design\nsame run", "Different run\npooled vs pooled",
             "Different run\nsingle unit vs pooled"]
CAT_COLORS = dict(zip(CATEGORIES, ["#005f73", "#0a9396", "#ae2012", "#780000"]))
COMP_METRICS = ["aitchison", "total_variation", "jensen_shannon", "kl_a_to_b", "kl_b_to_a",
                "symmetric_kl", "hellinger"]
DIST_METRICS = ["energy_distance", "mmd_rbf"]


# ---------------------------------------------------------------- data access
def read_obs_columns(f, cols):
    obs = f["obs"]
    out = {}
    for c in cols:
        out[c] = read_elem(obs[c])
    df = pd.DataFrame(out)
    for c in df.columns:
        if isinstance(df[c].dtype, pd.CategoricalDtype):
            df[c] = df[c].astype(str)
    return df


def scatter_obs_names(f):
    names = list(f["obs"].attrs["column-order"])
    out = []
    for s in SCATTER:
        hit = [n for n in names if n == s or n.endswith(" :: " + s)]
        if len(hit) != 1:
            raise KeyError(f"scatter column {s!r} not uniquely found: {hit}")
        out.append(hit[0])
    return out


def read_rows(X, idx):
    """Read rows of a dense h5py dataset, using contiguous slices where possible."""
    idx = np.sort(idx)
    breaks = np.where(np.diff(idx) != 1)[0] + 1
    blocks = np.split(idx, breaks)
    return np.concatenate([X[b[0]:b[-1] + 1] for b in blocks], axis=0)


def apply_harvest_days(designs, lab_sheet):
    lab = pd.read_excel(lab_sheet, sheet_name="Exp_id").iloc[:20]
    lab = lab.dropna(subset=["experiment_id"]).astype({"experiment_id": int})
    harvest = dict(zip(lab["experiment_id"], lab["days_of_culture"].astype(float)))
    designs["days_in_recipe"] = designs["days_of_culture"]
    m = designs["experiment_id"].eq("LPHO015")
    missing = set(designs.index[m]) - set(harvest)
    if missing:
        raise ValueError(f"LPHO015 designs missing from lab sheet: {missing}")
    designs.loc[m, "days_of_culture"] = designs.index[m].map(harvest)
    for d, days in DAYS_OVERRIDE.items():
        if d in designs.index:
            designs.loc[d, "days_of_culture"] = float(days)
    return designs


def identical_groups(designs):
    designs = designs.drop(index=[d for d in EXCLUDE_FROM_GROUPS if d in designs.index])
    key = designs[PARAMS].astype(float).round(4).astype(str).agg("|".join, axis=1)
    groups = {}
    for _, members in key.groupby(key):
        if len(members) > 1:
            ds = sorted(members.index)
            groups[" = ".join(map(str, ds))] = ds
    return groups


# ---------------------------------------------------------------- metrics
def composition_metrics(ca, cb, pseudocount):
    pa = (ca + pseudocount) / (ca + pseudocount).sum()
    pb = (cb + pseudocount) / (cb + pseudocount).sum()
    clr_a, clr_b = np.log(pa) - np.log(pa).mean(), np.log(pb) - np.log(pb).mean()
    m = 0.5 * (pa + pb)
    kl_ab, kl_ba = rel_entr(pa, pb).sum(), rel_entr(pb, pa).sum()
    return {
        "aitchison": float(np.linalg.norm(clr_a - clr_b)),
        "total_variation": float(0.5 * np.abs(pa - pb).sum()),
        "jensen_shannon": float(0.5 * rel_entr(pa, m).sum() + 0.5 * rel_entr(pb, m).sum()),
        "kl_a_to_b": float(kl_ab),
        "kl_b_to_a": float(kl_ba),
        "symmetric_kl": float(0.5 * (kl_ab + kl_ba)),
        "hellinger": float(np.sqrt(0.5 * ((np.sqrt(pa) - np.sqrt(pb)) ** 2).sum())),
    }


def mmd_rbf(a, b):
    """Unbiased MMD^2 with a Gaussian kernel, bandwidth = median pairwise distance (pooled)."""
    z = np.concatenate([a, b])
    d = pairwise_distances(z, metric="sqeuclidean")
    sigma2 = np.median(d[np.triu_indices_from(d, k=1)])
    k = np.exp(-d / sigma2)
    n, m = len(a), len(b)
    kxx, kyy, kxy = k[:n, :n], k[n:, n:], k[:n, n:]
    return float((kxx.sum() - np.trace(kxx)) / (n * (n - 1))
                 + (kyy.sum() - np.trace(kyy)) / (m * (m - 1)) - 2 * kxy.mean())


def pair_category(wa, wb):
    if wa["experiment_number"] == wb["experiment_number"]:
        return CATEGORIES[0]
    if wa["experiment_id"] == wb["experiment_id"]:
        return CATEGORIES[1]
    if wa["source_id"] == "pooled" and wb["source_id"] == "pooled":
        return CATEGORIES[2]
    return CATEGORIES[3]


# ---------------------------------------------------------------- plotting
def style():
    sns.set_style("white")
    plt.rcParams.update({"font.size": 10, "axes.titlesize": 11, "axes.labelsize": 11,
                         "svg.fonttype": "none", "figure.dpi": 150})


def save(fig, out, name):
    for ext in ("svg", "png"):
        fig.savefig(out / f"{name}.{ext}", dpi=300, bbox_inches="tight")
    plt.close(fig)


def ct_palette(classes):
    extra = iter(FALLBACK * 4)
    return {c: CT_COLORS.get(c) or next(extra) for c in classes}


def plot_compositions(props, wells, groups, classes, out):
    pal = ct_palette(classes)
    n = len(groups)
    ncol = 3
    nrow = int(np.ceil(n / ncol))
    fig, axes = plt.subplots(nrow, ncol, figsize=(5.2 * ncol, 3.2 * nrow), squeeze=False)
    for ax, (gname, ds) in zip(axes.flat, groups.items()):
        w = wells[wells["experiment_number"].isin(ds)].sort_values(["experiment_number", "replicate"])
        p = props.loc[w.index, classes]
        bottom = np.zeros(len(p))
        x = np.arange(len(p))
        for c in classes:
            ax.bar(x, p[c].values, bottom=bottom, color=pal[c], width=0.85, linewidth=0)
            bottom += p[c].values
        labels = [f"{d}" for d in w["experiment_number"]]
        ax.set_xticks(x, labels, rotation=90, fontsize=7)
        runs = w["experiment_id"] + " (" + w["source_id"] + ")"
        for b in np.where(runs.values[1:] != runs.values[:-1])[0]:
            ax.axvline(b + 0.5, color="black", lw=1)
        ax.set_title(f"{gname}\n" + " | ".join(dict.fromkeys(runs)), fontsize=8)
        ax.set_ylim(0, 1)
        ax.set_ylabel("Proportion")
        sns.despine(ax=ax)
    for ax in axes.flat[n:]:
        ax.axis("off")
    handles = [plt.Rectangle((0, 0), 1, 1, color=pal[c]) for c in classes]
    fig.tight_layout(rect=(0, 0, 0.9, 1))
    fig.legend(handles, classes, loc="center left", bbox_to_anchor=(0.9, 0.5), frameon=False, fontsize=8)
    save(fig, out, "composition_per_well_by_group")


def plot_distances(pairs, out):
    metrics = ["aitchison", "jensen_shannon", "symmetric_kl", "total_variation", "hellinger",
               "energy_distance", "mmd_rbf"]
    cats = [c for c in CATEGORIES if c in set(pairs["category"])]
    fig, axes = plt.subplots(1, len(metrics), figsize=(2.6 * len(metrics), 3.6))
    for ax, m in zip(axes, metrics):
        sns.boxplot(pairs, x="category", y=m, hue="category", order=cats, palette=CAT_COLORS, ax=ax,
                    showfliers=False, width=0.6, boxprops={"alpha": 0.6}, legend=False)
        sns.stripplot(pairs, x="category", y=m, hue="category", order=cats, palette=CAT_COLORS, ax=ax,
                      size=2, alpha=0.6, jitter=0.2, legend=False)
        ax.set_xticks(range(len(cats)), [CAT_SHORT[CATEGORIES.index(c)] for c in cats],
                      rotation=60, ha="right", fontsize=8)
        ax.set_xlabel("")
        ax.set_title(m.replace("_", " "))
        ax.set_ylabel("")
        sns.despine(ax=ax)
    fig.tight_layout()
    save(fig, out, "distances_by_pair_category")


def plot_edist_heatmaps(pairs, wells, groups, out):
    cross = {g: ds for g, ds in groups.items()
             if wells.loc[wells["experiment_number"].isin(ds), "experiment_id"].nunique() > 1}
    if not cross:
        return
    fig, axes = plt.subplots(1, len(cross), figsize=(4.2 * len(cross), 3.8), squeeze=False)
    for ax, (g, ds) in zip(axes.flat, cross.items()):
        w = wells[wells["experiment_number"].isin(ds)].sort_values(["experiment_id", "experiment_number", "replicate"])
        ids = list(w.index)
        mat = pd.DataFrame(0.0, index=ids, columns=ids)
        sub = pairs[pairs["well_a"].isin(ids) & pairs["well_b"].isin(ids)]
        for r in sub.itertuples():
            mat.loc[r.well_a, r.well_b] = mat.loc[r.well_b, r.well_a] = r.energy_distance
        lab = (w["experiment_number"].astype(str) + " " + w["experiment_id"]).tolist()
        sns.heatmap(mat.values, ax=ax, cmap="magma_r", xticklabels=lab, yticklabels=lab,
                    cbar_kws={"label": "Energy distance"}, square=True)
        ax.tick_params(labelsize=6)
        ax.set_title(g, fontsize=9)
    fig.tight_layout()
    save(fig, out, "energy_distance_heatmaps_cross_run_groups")


# ---------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--adata", required=True)
    ap.add_argument("--lab-sheet", required=True, help="LPHO015 sample sheet (xlsx)")
    ap.add_argument("--classifier", required=True, help="TargetPredictionModel .pkl")
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--groups", default="", help="comma-separated group names to restrict to (test runs)")
    ap.add_argument("--max-groups", type=int, default=0, help="keep only the first N groups (test runs)")
    ap.add_argument("--cells-per-well", type=int, default=50_000)
    ap.add_argument("--dist-cells", type=int, default=2_000)
    ap.add_argument("--min-cells", type=int, default=1_000)
    ap.add_argument("--pseudocount", type=float, default=0.5, help="added to each cell-type count")
    ap.add_argument("--n-boot", type=int, default=1_000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--threads", type=int, default=int(os.environ.get("SLURM_CPUS_PER_TASK", 4)))
    a = ap.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    torch.set_num_threads(a.threads)
    rng = np.random.default_rng(a.seed)
    out = Path(a.out_dir)
    (out / "figures").mkdir(parents=True, exist_ok=True)

    # 1. designs, groups, cells -------------------------------------------------
    with h5py.File(a.adata, "r") as f:
        log.info("reading obs metadata")
        meta = read_obs_columns(f, WELL_META + PARAMS)
        meta["experiment_number"] = meta["experiment_number"].astype(int)
        designs = meta.groupby("experiment_number")[["experiment_id"] + PARAMS].first()
        designs = apply_harvest_days(designs, a.lab_sheet)
        groups = identical_groups(designs)
        if a.groups:
            keep = {g.strip() for g in a.groups.split(",")}
            groups = {g: ds for g, ds in groups.items() if g in keep}
        if a.max_groups:
            groups = dict(list(groups.items())[:a.max_groups])
        sel = sorted({d for ds in groups.values() for d in ds})
        log.info(f"{len(groups)} groups, {len(sel)} designs")

        mask = meta["experiment_number"].isin(sel).values
        meta = meta.loc[mask, WELL_META].copy()
        meta["row"] = np.where(mask)[0]
        meta["well"] = (meta["experiment_number"].astype(str) + "|" + meta["experiment_id"] + "|"
                        + meta["date"] + "|" + meta["plate"].astype(str) + "|" + meta["well_id"])

        scatter_cols = scatter_obs_names(f)
        var_names = read_elem(f["var"]).index.astype(str)
        if not isinstance(f["X"], h5py.Dataset):
            raise TypeError("expected dense X")
        X_ds = f["X"]

        wells = meta.groupby("well")[WELL_META].first()
        wells["n_cells_total"] = meta.groupby("well").size()
        excluded = wells[wells["n_cells_total"] < a.min_cells]
        wells = wells[wells["n_cells_total"] >= a.min_cells].copy()
        log.info(f"{len(wells)} wells kept, {len(excluded)} excluded (< {a.min_cells} cells)")

        # classifier and its standardisation
        log.info("loading classifier")
        if not torch.cuda.is_available():
            # checkpoint was saved with CUDA tensors; map them to CPU when loading
            _torch_load = torch.load
            torch.load = lambda *args, **kw: _torch_load(*args, **{**kw, "map_location": "cpu"})
            try:
                clf = TargetPredictionModel.load(a.classifier)
            finally:
                torch.load = _torch_load
            clf.target_prediction_model.to("cpu")
            clf.device = "cpu"
        else:
            clf = TargetPredictionModel.load(a.classifier)
        tad = clf.train_data.adata
        ch, sc_p = tad.uns["X_channel_params"], tad.uns["X_scatter_params"]
        train_vars = tad.var_names.astype(str)
        col_idx = var_names.get_indexer(train_vars)
        if (col_idx < 0).any():
            raise KeyError(f"channels missing in dataset: {list(train_vars[col_idx < 0])}")
        le = LabelEncoder().fit(tad.obs["cell_type"].values)
        classes = np.array(le.classes_.tolist())
        dev = getattr(clf, "device", "cpu")

        counts, feats = {}, {}
        for i, (wkey, w) in enumerate(wells.iterrows()):
            rows = meta.loc[meta["well"] == wkey, "row"].values
            if len(rows) > a.cells_per_well:
                rows = rng.choice(rows, a.cells_per_well, replace=False)
            rows = np.sort(rows)
            xc = read_rows(X_ds, rows)[:, col_idx].astype(np.float64)
            xs = np.stack([read_rows(f["obs"][c] if isinstance(f["obs"][c], h5py.Dataset) else f["obs"][c]["values"], rows)
                           for c in scatter_cols], axis=1).astype(np.float64)
            xc = (xc - ch["mean"]) / ch["std"]
            xs = (xs - sc_p["mean"]) / sc_p["std"]
            x = np.concatenate([xc, xs], axis=1).astype(np.float32)
            preds = []
            for s in range(0, len(x), 8192):
                xb = torch.from_numpy(x[s:s + 8192]).to(dev)
                preds.append(clf.predict(xb)["cell_type"].argmax(1).cpu().numpy())
            lab = classes[np.concatenate(preds)]
            counts[wkey] = pd.Series(lab).value_counts().reindex(classes, fill_value=0)
            feats[wkey] = x[rng.choice(len(x), min(a.dist_cells, len(x)), replace=False)]
            if i % 10 == 0:
                log.info(f"  labelled well {i + 1}/{len(wells)}")

    counts = pd.DataFrame(counts).T.loc[wells.index]
    wells["n_cells_labelled"] = counts.sum(axis=1)
    props = counts.div(counts.sum(axis=1), axis=0)
    wells["days_of_culture_harvest"] = wells["experiment_number"].map(designs["days_of_culture"])
    wells["group"] = wells["experiment_number"].map({d: g for g, ds in groups.items() for d in ds})

    # 2. pairwise distances ------------------------------------------------------
    log.info("pairwise distances")
    rec = []
    for g, ds in groups.items():
        ids = list(wells.index[wells["experiment_number"].isin(ds)])
        for i in range(len(ids)):
            for k in range(i + 1, len(ids)):
                wa, wb = wells.loc[ids[i]], wells.loc[ids[k]]
                r = {"group": g, "well_a": ids[i], "well_b": ids[k],
                     "design_a": wa["experiment_number"], "design_b": wb["experiment_number"],
                     "run_a": wa["experiment_id"], "run_b": wb["experiment_id"],
                     "source_a": wa["source_id"], "source_b": wb["source_id"],
                     "category": pair_category(wa, wb)}
                r.update(composition_metrics(counts.loc[ids[i]].values.astype(float),
                                             counts.loc[ids[k]].values.astype(float), a.pseudocount))
                r["energy_distance"] = float(compute_e_distance(feats[ids[i]], feats[ids[k]]))
                r["mmd_rbf"] = mmd_rbf(feats[ids[i]], feats[ids[k]])
                rec.append(r)
    pairs = pd.DataFrame(rec)

    # 3. summaries ---------------------------------------------------------------
    metrics = COMP_METRICS + DIST_METRICS
    summ = (pairs.groupby("category")[metrics]
            .agg(["count", "median", lambda s: s.quantile(0.25), lambda s: s.quantile(0.75), "mean"]))
    summ.columns = [f"{m}_{s}".replace("<lambda_0>", "q25").replace("<lambda_1>", "q75") for m, s in summ.columns]
    summ = summ.reindex([c for c in CATEGORIES if c in summ.index])

    # between-run / within-run ratio per cross-run group, bootstrapping wells within design
    ratio_rec = []
    for g, ds in groups.items():
        gw = wells[wells["experiment_number"].isin(ds)]
        if gw["experiment_id"].nunique() < 2:
            continue
        gp = pairs[pairs["group"] == g]
        for m in ["aitchison", "jensen_shannon", "symmetric_kl", "energy_distance"]:
            def ratio(sel_wells):
                s = gp[gp["well_a"].isin(sel_wells) & gp["well_b"].isin(sel_wells)]
                between = s.loc[s["run_a"] != s["run_b"], m].mean()
                within = s.loc[s["category"] == CATEGORIES[0], m].mean()
                return between / within if within > 0 else np.nan
            est = ratio(set(gw.index))
            boots = []
            for _ in range(a.n_boot):
                bs = set()
                for _, dw in gw.groupby("experiment_number"):
                    bs.update(rng.choice(dw.index, len(dw), replace=True))
                boots.append(ratio(bs))
            boots = np.array(boots, dtype=float)
            ratio_rec.append({"group": g, "metric": m, "between_over_within": est,
                              "ci95_low": np.nanpercentile(boots, 2.5),
                              "ci95_high": np.nanpercentile(boots, 97.5),
                              "runs": " | ".join(sorted(gw["experiment_id"].unique())),
                              "sources": " | ".join(sorted(gw["source_id"].unique()))})
    ratios = pd.DataFrame(ratio_rec)

    # 4. write -------------------------------------------------------------------
    wells_out = wells.join(counts.add_prefix("count_")).join(props.add_prefix("prop_"))
    wells_out.to_csv(out / "wells_composition.csv")
    excluded.to_csv(out / "excluded_wells.csv")
    pairs.to_csv(out / "pairwise_distances.csv", index=False)
    summ.to_csv(out / "summary_by_pair_category.csv")
    ratios.to_csv(out / "between_within_ratios.csv", index=False)
    pd.Series(groups).apply(lambda ds: ", ".join(map(str, ds))).rename("designs").to_csv(out / "groups.csv")
    json.dump({"args": vars(a), "classes": classes.tolist(), "days_override": DAYS_OVERRIDE, "excluded_from_groups": sorted(EXCLUDE_FROM_GROUPS),
               "n_groups": len(groups), "n_wells": int(len(wells)), "n_pairs": int(len(pairs))},
              open(out / "run_info.json", "w"), indent=2)

    style()
    fig_dir = out / "figures"
    plot_compositions(props, wells, groups, list(classes), fig_dir)
    plot_distances(pairs, fig_dir)
    plot_edist_heatmaps(pairs, wells, groups, fig_dir)
    log.info(f"done: {len(groups)} groups, {len(wells)} wells, {len(pairs)} pairs -> {out}")


if __name__ == "__main__":
    main()
