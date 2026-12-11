"""Read-only check of the evaluation classifier (easy-monkey-341) for R1.2.v.

Answers, without changing anything:
  1. which data the classifier was trained on: designs and cells in the training data stored in the
     checkpoint, and which candidate annotated file they match;
  2. whether the nine hold-out designs were among its training cells;
  3. its settings (scalar attributes of the model and its training data), and, if the wandb run is found,
     the resolved hydra config of the run, so that it can be retrained with the same configuration.
Writes only to --out-dir.
"""

import argparse
import glob
import json
import logging
import os
import subprocess
from pathlib import Path

import anndata as ad
import numpy as np
import pandas as pd
from labcompass.models import TargetPredictionModel

log = logging.getLogger("clf_check")


def scalars(obj, depth=0, max_depth=2, prefix=""):
    """Plain (json-serialisable) attributes of an object, a few levels deep."""
    out = {}
    if depth > max_depth or not hasattr(obj, "__dict__"):
        return out
    for k, v in vars(obj).items():
        key = f"{prefix}{k}"
        if isinstance(v, (int, float, str, bool)) or v is None:
            out[key] = v
        elif isinstance(v, (list, tuple)) and len(v) < 50 and all(isinstance(x, (int, float, str, bool)) for x in v):
            out[key] = list(v)
        elif isinstance(v, dict) and len(v) < 50:
            try:
                json.dumps(v)
                out[key] = v
            except TypeError:
                out[key] = {kk: str(vv)[:200] for kk, vv in v.items()}
        elif hasattr(v, "__dict__") and not hasattr(v, "obs") and "torch" not in type(v).__module__:
            out.update(scalars(v, depth + 1, max_depth, prefix=f"{key}."))
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--classifier", required=True)
    ap.add_argument("--holdout-json", required=True)
    ap.add_argument("--candidate", action="append", default=[], help="annotated h5ad that may be the training file")
    ap.add_argument("--wandb-dir", default=None, help="wandb dir of the classifier sweep, searched for the run name")
    ap.add_argument("--design-col", default="experiment_number")
    ap.add_argument("--out-dir", required=True)
    a = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    out = Path(a.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    holdout = sorted(int(d) for d in json.load(open(a.holdout_json))["held_out"])
    run_name = Path(a.classifier).name.split("_")[0]
    report = {"classifier": a.classifier, "run_name": run_name, "holdout": holdout}

    # 1. training data stored in the checkpoint
    # the checkpoint was saved from a GPU; map its tensors to the CPU (this job runs on a CPU node)
    import torch
    original = torch.load
    torch.load = lambda *args, **kw: original(*args, **{"map_location": "cpu", **kw})
    clf = TargetPredictionModel.load(a.classifier)
    torch.load = original
    td = clf.train_data.adata
    obs = td.obs
    report["train_cells"] = int(td.n_obs)
    report["train_obs_columns"] = list(obs.columns)
    report["train_obsm_keys"] = list(getattr(td, "obsm", {}).keys())
    report["train_uns_keys"] = list(td.uns.keys())
    if a.design_col in obs.columns:
        counts = obs[a.design_col].astype(int).value_counts().sort_index()
        counts.rename("cells").to_csv(out / "classifier_train_designs.csv")
        report["train_designs"] = int(len(counts))
        report["holdout_in_train"] = {d: int(counts.get(d, 0)) for d in holdout}
    else:
        report["train_designs"] = None
        report["holdout_in_train"] = f"no {a.design_col} column in the stored training obs"
    for col in ("experiment_id", "cell_type"):
        if col in obs.columns:
            report[f"train_{col}_counts"] = obs[col].astype(str).value_counts().to_dict()
    log.info(json.dumps({k: report[k] for k in ("train_cells", "train_designs", "holdout_in_train")}, default=str))

    # the classifier's own standardisation parameters (fit on its training split)
    report["standardisation_param_keys"] = [k for k in td.uns if k.endswith("_params")]

    # 2. settings
    report["model_scalars"] = scalars(clf)

    # 3. which candidate file the training cells come from (the stored training data is the 70% split)
    cands = []
    for path in a.candidate:
        c = ad.read_h5ad(path, backed="r")
        co = c.obs
        info = {"file": path, "cells": int(c.n_obs)}
        if a.design_col in co.columns:
            cc = co[a.design_col].astype(int).value_counts()
            info["designs"] = int(len(cc))
            info["holdout_cells"] = {d: int(cc.get(d, 0)) for d in holdout}
            info["train_designs_subset_of_file"] = (bool(set(counts.index) <= set(cc.index))
                                                    if report["train_designs"] else None)
        info["train_index_in_file_frac"] = float(np.mean(obs.index.isin(co.index)))
        info["train_fraction_of_file"] = float(td.n_obs / c.n_obs)
        cands.append(info)
        log.info(json.dumps(info, default=str))
        del c
    report["candidates"] = cands

    # 4. the run's hydra config, if the wandb run can be found by name
    if a.wandb_dir:
        hits = []
        for f in sorted(glob.glob(f"{a.wandb_dir}/*/run-*.wandb")):
            r = subprocess.run(["grep", "-a", "-c", run_name, f], capture_output=True, text=True)
            if r.stdout.strip() not in ("", "0"):
                hits.append(f)
        report["wandb_run_files"] = hits
        for h in hits:
            cfg = Path(h).parent / "files" / "config.yaml"
            if cfg.exists():
                report.setdefault("wandb_config_files", []).append(str(cfg))
                (out / f"{run_name}_wandb_config.yaml").write_text(cfg.read_text())
        log.info(f"wandb run files for {run_name}: {hits}")

    json.dump(report, open(out / "classifier_check.json", "w"), indent=2, default=str)
    log.info(f"done -> {out}")


if __name__ == "__main__":
    main()
