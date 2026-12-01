"""Label every cell (up to a cap per well) of the cumulative dataset with one classifier and
write per-well cell-type counts. Used to rank generated designs for the multi-donor panel
(referee comment R1.1.iii) against all measured designs on a single annotation.

Same labelling as R1.1_donor_reproducibility.py (classifier, standardisation, harvest-day
overrides). Read-only on all inputs.
"""

import argparse
import importlib.util
import json
import logging
import os
from pathlib import Path

import h5py
import numpy as np
import pandas as pd
import torch
from anndata.io import read_elem
from sklearn.preprocessing import LabelEncoder

from labcompass.models import TargetPredictionModel

_spec = importlib.util.spec_from_file_location(
    "repro", Path(__file__).with_name("R1.1_donor_reproducibility.py"))
repro = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(repro)

log = logging.getLogger("R1.1-label")
EXTRA_META = ["cell_counts", "count_beads", "total_count_beads", "absolute_number_multiplier_[2^n]",
              "counts_source_cell_phenotype"]


def load_classifier(path):
    if torch.cuda.is_available():
        return TargetPredictionModel.load(path)
    _torch_load = torch.load
    torch.load = lambda *args, **kw: _torch_load(*args, **{**kw, "map_location": "cpu"})
    try:
        clf = TargetPredictionModel.load(path)
    finally:
        torch.load = _torch_load
    clf.target_prediction_model.to("cpu")
    clf.device = "cpu"
    return clf


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--adata", required=True)
    ap.add_argument("--lab-sheet", required=True)
    ap.add_argument("--classifier", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--cells-per-well", type=int, default=20_000)
    ap.add_argument("--designs", default="", help="comma-separated design numbers (default: all)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--threads", type=int, default=int(os.environ.get("SLURM_CPUS_PER_TASK", 4)))
    a = ap.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    torch.set_num_threads(a.threads)
    rng = np.random.default_rng(a.seed)
    out = Path(a.out_dir)
    out.mkdir(parents=True, exist_ok=True)

    with h5py.File(a.adata, "r") as f:
        log.info("reading obs metadata")
        meta = repro.read_obs_columns(f, repro.WELL_META + repro.PARAMS + EXTRA_META)
        meta["experiment_number"] = meta["experiment_number"].astype(int)
        designs = meta.groupby("experiment_number")[["experiment_id"] + repro.PARAMS].first()
        designs = repro.apply_harvest_days(designs, a.lab_sheet)
        if a.designs:
            keep = {int(d) for d in a.designs.split(",")}
            meta = meta[meta["experiment_number"].isin(keep)]
        meta["row"] = meta.index.values
        meta["well"] = (meta["experiment_number"].astype(str) + "|" + meta["experiment_id"] + "|"
                        + meta["date"] + "|" + meta["plate"].astype(str) + "|" + meta["well_id"])
        wells = meta.groupby("well")[repro.WELL_META + EXTRA_META].first()
        wells["n_cells_total"] = meta.groupby("well").size()
        rows_by_well = meta.groupby("well")["row"].apply(np.asarray)
        log.info(f"{len(wells)} wells, {wells['experiment_number'].nunique()} designs")

        scatter_cols = repro.scatter_obs_names(f)
        var_names = read_elem(f["var"]).index.astype(str)
        X_ds = f["X"]

        clf = load_classifier(a.classifier)
        tad = clf.train_data.adata
        ch, sc_p = tad.uns["X_channel_params"], tad.uns["X_scatter_params"]
        col_idx = var_names.get_indexer(tad.var_names.astype(str))
        if (col_idx < 0).any():
            raise KeyError("classifier channels missing in dataset")
        classes = np.array(LabelEncoder().fit(tad.obs["cell_type"].values).classes_.tolist())

        counts = {}
        for i, wkey in enumerate(wells.index):
            rows = rows_by_well[wkey]
            if len(rows) > a.cells_per_well:
                rows = rng.choice(rows, a.cells_per_well, replace=False)
            rows = np.sort(rows)
            xc = (repro.read_rows(X_ds, rows)[:, col_idx].astype(np.float64) - ch["mean"]) / ch["std"]
            xs = np.stack([repro.read_rows(f["obs"][c], rows) for c in scatter_cols], axis=1).astype(np.float64)
            xs = (xs - sc_p["mean"]) / sc_p["std"]
            x = np.concatenate([xc, xs], axis=1).astype(np.float32)
            preds = [clf.predict(torch.from_numpy(x[s:s + 8192]))["cell_type"].argmax(1).numpy()
                     for s in range(0, len(x), 8192)]
            counts[wkey] = pd.Series(classes[np.concatenate(preds)]).value_counts().reindex(classes, fill_value=0)
            if i % 50 == 0:
                log.info(f"  well {i + 1}/{len(wells)}")

    counts = pd.DataFrame(counts).T.loc[wells.index]
    wells["n_cells_labelled"] = counts.sum(axis=1)
    wells["days_of_culture_harvest"] = wells["experiment_number"].map(designs["days_of_culture"])
    wells["days_in_recipe"] = wells["experiment_number"].map(designs["days_in_recipe"])
    out_df = wells.join(counts.add_prefix("count_")).join(counts.div(counts.sum(axis=1), axis=0).add_prefix("prop_"))
    out_df.to_csv(out / "wells_composition_all.csv")
    designs.to_csv(out / "designs_parameters.csv")
    json.dump({"args": vars(a), "classes": classes.tolist(), "n_wells": int(len(wells))},
              open(out / "run_info.json", "w"), indent=2)
    log.info(f"done: {len(wells)} wells -> {out}")


if __name__ == "__main__":
    main()
