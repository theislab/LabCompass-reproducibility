"""
R1.1 (iii): variability arising from synthetic-cell sampling.

The referee asks that model-side variability be separated from wet-lab variability.
The forward model sees only the recipe: it has no donor, run or well input, so every
difference between two generations of the same design is sampling noise.  This script
puts that noise on the same axis as the wet-lab variance ladder.

For each of the 146 wells that make up the replicate groups in reproducibility/full we
build two matched surrogates of that well:

  synthetic   generate exactly n_cells_labelled cells from the released Loop 4 forward
              model (fast-gorge-13 + easy-monkey-341) conditioned on that well's recipe,
              with an independent noise draw per well.
  multinomial draw the same number of cells from the design's pooled measured
              composition.  This is the pure counting floor: what two wells would look
              like if they differed only by finite sampling at that depth.

The same 220 "replicate wells (same design, same run)" pairs are then recomputed on each
surrogate, so the three rungs differ only in where the cells came from.

Also reported, separately and labelled as accuracy rather than variance: the distance
between each well's synthetic and measured composition.
"""
import argparse, importlib.util, json, logging, os, sys
from itertools import combinations
from pathlib import Path
import numpy as np, pandas as pd

REPO = Path(__file__).resolve().parents[2]
os.environ["REPO_ROOT"] = str(REPO)
sys.path.insert(0, str(REPO / "shared_utils"))
import hydra  # noqa: E402
import torch  # noqa: E402
from experiment_utils import generate_with_condition, get_forward_model  # noqa: E402

log = logging.getLogger("R1.1-synthetic")
HERE = Path(__file__).resolve().parent
BASE = REPO / "project_folder/revisions/R1.1_donors"
FULL = BASE / "reproducibility/full"
WELL_CAT = "Replicate wells (same design, same run)"


def load_mod(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    m = importlib.util.module_from_spec(spec)
    sys.modules[name] = m
    spec.loader.exec_module(m)
    return m


def compose():
    with hydra.initialize(version_base=None, config_path="../../inverse/loss_guidance/config"):
        return hydra.compose(config_name="run_inverse",
                             overrides=["annotation=bloodplus_loop3", "paths=loop4_replicate"])


def well_key(df):
    return (df["experiment_number"].astype(int).astype(str) + "|" + df["experiment_id"].astype(str)
            + "|" + df["date"].astype(str) + "|" + df["plate"].astype(str)
            + "|" + df["well_id"].astype(str))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--num-time-steps", type=int, default=100)
    ap.add_argument("--pseudocount", type=float, default=0.5)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--max-cells", type=int, default=20000)
    ap.add_argument("--out", default=str(BASE / "synthetic_sampling"))
    a = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)

    repro = load_mod("repro", HERE / "R1.1_donor_reproducibility.py")
    lineage = load_mod("lineage", HERE / "R1.1_lineage_replot.py")

    # ------------------------------------------------------------------ real data
    wc = pd.read_csv(FULL / "wells_composition.csv")
    pw = pd.read_csv(FULL / "pairwise_distances.csv")
    cnt_cols = [c for c in wc.columns if c.startswith("count_") and c != "count_beads"]
    cts = [c[len("count_"):] for c in cnt_cols]
    wc["design"] = wc["well"].str.split("|").str[0].astype(int)
    wc = wc.set_index("well")
    log.info(f"{len(wc)} wells, {wc.design.nunique()} designs, {len(cts)} cell types")

    pairs = pw[pw.category == WELL_CAT].copy()
    assert set(pairs.well_a) | set(pairs.well_b) <= set(wc.index)
    log.info(f"{len(pairs)} replicate-well pairs across {pairs.design_a.nunique()} designs")

    meta = pd.read_csv(BASE / "wells.csv")
    meta["well"] = well_key(meta)
    dup = meta["well"].duplicated().sum()
    assert dup == 0, f"{dup} duplicated well keys in wells.csv"
    meta = meta.set_index("well")
    missing = [w for w in wc.index if w not in meta.index]
    assert not missing, f"{len(missing)} wells not found in wells.csv, e.g. {missing[:3]}"
    meta = meta.loc[wc.index]

    # ------------------------------------------------------------------ the model
    cfg = compose()
    protocol_cols = list(cfg.annotation.protocol_columns)
    log.info(f"protocol columns ({len(protocol_cols)}): {protocol_cols}")
    absent = [c for c in protocol_cols if c not in meta.columns]
    assert not absent, f"protocol columns missing from wells.csv: {absent}"

    cond = pd.DataFrame(0.0, index=meta.index, columns=protocol_cols)
    for c in protocol_cols:
        cond[c] = meta[c].astype(float).values
    assert cond.notna().all().all(), "NaN in the condition matrix"

    fwd, (fm, clf) = get_forward_model(cfg, logger=log)
    from sklearn.preprocessing import LabelEncoder
    classes = list(LabelEncoder().fit(clf.train_data.adata.obs["cell_type"].values).classes_)
    assert set(classes) == set(cts), (f"classifier classes differ from the measured columns: "
                                      f"only in model {sorted(set(classes) - set(cts))}, "
                                      f"only in data {sorted(set(cts) - set(classes))}")
    order = [classes.index(c) for c in cts]          # reorder model output to the data's order

    # ------------------------------------------------------------------ surrogates
    real = wc[cnt_cols].to_numpy(float)
    depth = wc["n_cells_labelled"].astype(int).clip(upper=a.max_cells).to_numpy()
    log.info(f"depths: min {depth.min()} median {int(np.median(depth))} max {depth.max()} "
             f"total {depth.sum():,} cells to generate")

    syn = np.zeros_like(real)
    for i, w in enumerate(wc.index):
        torch.manual_seed(a.seed + i); np.random.seed(a.seed + i)
        pred = generate_with_condition(np.log1p(cond.loc[[w]].values), fwd, a.num_time_steps,
                                       {"method": "euler", "atol": 5e-5, "rtol": 5e-5}, None,
                                       num_samples=int(depth[i]), logger=None,
                                       cell_type_column="cell_type")
        lab = pred["ct_probs"].reshape(-1, len(classes)).argmax(-1)
        assert lab.size == depth[i], f"{lab.size} labels for {depth[i]} requested cells"
        syn[i] = np.bincount(lab, minlength=len(classes))[order]
        if (i + 1) % 20 == 0:
            log.info(f"generated {i + 1}/{len(wc)}")

    rng = np.random.default_rng(a.seed)
    pooled = wc.groupby("design")[cnt_cols].sum()
    pooled = (pooled.T / pooled.sum(1)).T
    multi = np.vstack([rng.multinomial(int(depth[i]), pooled.loc[wc.design.iloc[i]].values)
                       for i in range(len(wc))]).astype(float)

    counts = {"measured": real, "synthetic": syn, "multinomial": multi}
    for k, v in counts.items():
        frame = pd.DataFrame(v, index=wc.index, columns=cts)
        frame.insert(0, "design", wc.design.values)
        frame.to_csv(out / f"well_counts_{k}.csv")

    # ------------------------------------------------------------------ distances
    lin_map = lineage.LINEAGE_MAP
    lin_order = lineage.LINEAGE_ORDER
    unmapped = sorted(set(cts) - set(lin_map))
    assert not unmapped, f"cell types without a lineage: {unmapped}"
    L = pd.DataFrame({c: [1.0 if lin_map[t] == c else 0.0 for t in cts] for c in lin_order}).values

    idx = {w: i for i, w in enumerate(wc.index)}
    LABEL = {"measured": "Replicate wells (measured)",
             "synthetic": "Synthetic cells (model sampling)",
             "multinomial": "Counting noise (multinomial)"}
    rows, rows_l = [], []
    for src, M in counts.items():
        for _, p in pairs.iterrows():
            ia, ib = idx[p.well_a], idx[p.well_b]
            base = dict(source=src, category=LABEL[src], group=p.group, design=p.design_a,
                        well_a=p.well_a, well_b=p.well_b, run=p.run_a, cell_source=p.source_a)
            rows.append({**base, **repro.composition_metrics(M[ia], M[ib], a.pseudocount)})
            rows_l.append({**base, **repro.composition_metrics(M[ia] @ L, M[ib] @ L, a.pseudocount)})
    D = pd.DataFrame(rows); DL = pd.DataFrame(rows_l)
    D.to_csv(out / "pairwise_distances_synthetic.csv", index=False)
    DL.to_csv(out / "pairwise_distances_synthetic_lineage.csv", index=False)

    # model accuracy: synthetic vs measured, same well (not a variance term)
    acc = pd.DataFrame([
        dict(well=w, design=wc.design.iloc[i],
             **repro.composition_metrics(real[i], syn[i], a.pseudocount))
        for i, w in enumerate(wc.index)])
    acc.to_csv(out / "model_vs_measurement_per_well.csv", index=False)

    # ------------------------------------------------------------------ report
    mets = ["jensen_shannon", "aitchison", "total_variation", "hellinger", "symmetric_kl"]
    for name, df in (("CELL TYPE", D), ("LINEAGE", DL)):
        print(f"\n=== {name}: median (IQR) over the same {len(pairs)} replicate-well pairs ===")
        for src in ["multinomial", "synthetic", "measured"]:
            s = df[df.source == src]
            print(f"  {LABEL[src]:34s} " + "  ".join(
                f"{m}={s[m].median():.4f}" for m in mets))
    print("\n=== wet-lab ladder, for reference (cell type) ===")
    print(pw.groupby("category")[mets].median().round(4).to_string())
    print("\n=== model accuracy (synthetic vs measured, same well) ===")
    print(acc[mets].describe().loc[["25%", "50%", "75%"]].round(4).to_string())

    summ = (D.groupby("category")[mets].median()
            .join(D.groupby("category").size().rename("n_pairs")))
    summ.to_csv(out / "summary_synthetic_vs_measured.csv")
    json.dump({"n_wells": len(wc), "n_pairs": int(len(pairs)), "cells_generated": int(depth.sum()),
               "num_time_steps": a.num_time_steps, "seed": a.seed,
               "model": "fast-gorge-13 (flow) + easy-monkey-341 (classifier)"},
              open(out / "run_info.json", "w"), indent=2)
    print("\nwrote to", out, flush=True)


if __name__ == "__main__":
    main()
