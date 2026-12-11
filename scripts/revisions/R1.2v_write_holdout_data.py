"""Write the per-stage training files without the hold-out designs, and the hold-out test file (R1.2.v).

For each stage (D1, D2, D2.5, D3, D4) the paper's training file is read, the cells of the hold-out designs
are removed, protocol columns missing from earlier stages (IL-7, M-CSF, LY cocktail) are added as zeros so
that every stage has the same 15-parameter input, and the result is written to <out-dir>/<stage>/.
The hold-out cells are taken from the D4 file and written to <out-dir>/test/. The originals are only read.

Checks, written to <out-dir>/checks/:
  - stage_designs.csv: the designs (and cell counts) in every stage file before removal, i.e. the actual
    design membership of each stage, and whether the stages are nested;
  - holdout_removal.csv: per stage and hold-out design, the cells removed (must be > 0 for every stage);
  - summary.json: cells before/after, columns filled, absence of hold-out and LPHO015 designs after removal.
The job fails if a hold-out design is missing from a stage, survives removal, or LPHO015 cells are present.

--keep-holdout (arm C): the hold-out designs are kept in every stage file (only checked to be present) and
no test file is written; the column filling and the LPHO015 check are unchanged.
"""

import argparse
import json
import logging
from pathlib import Path

import anndata as ad
import numpy as np
import pandas as pd

log = logging.getLogger("R1.2v_data")
PROTOCOL_COLUMNS = ["gm-csf_[ng_ml]", "tpo_[ng_ml]", "sr1_[nm]", "um171_[nm]", "um729_[µm]",
                    "scf_[ng_ml]", "butyzamide_[nm]", "retinoic_acid_[µm]", "ldl_[ng_ml]",
                    "il3_[ng_ml]", "o2_[%]", "days_of_culture", "il7_[ng_ml]", "mcsf_[ng_ml]",
                    "ly_cocktail_[ul/well]"]
FILLABLE = ["il7_[ng_ml]", "mcsf_[ng_ml]", "ly_cocktail_[ul/well]"]
PROSPECTIVE_RUN = "LPHO015"


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--stage", action="append", required=True, metavar="NAME=PATH",
                    help="stage name and its training file, in stage order (repeat)")
    ap.add_argument("--holdout-json", required=True, help="run_info.json of the hold-out draw (key 'held_out')")
    ap.add_argument("--design-col", default="experiment_number")
    ap.add_argument("--run-col", default="experiment_id")
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--check-only", action="store_true", help="read obs only and write the checks, no data")
    ap.add_argument("--keep-holdout", action="store_true", help="keep the hold-out designs in training (arm C)")
    a = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    out = Path(a.out_dir)
    (out / "checks").mkdir(parents=True, exist_ok=True)
    holdout = sorted(int(d) for d in json.load(open(a.holdout_json))["held_out"])
    stages = [s.split("=", 1) for s in a.stage]
    log.info(f"hold-out designs: {holdout}")

    membership, removal, summary = {}, [], {"holdout": holdout, "stages": {}}
    last_file = None
    for name, path in stages:
        log.info(f"[{name}] reading {path}")
        A = ad.read_h5ad(path, backed="r") if a.check_only else ad.read_h5ad(path)
        obs = A.obs
        for col in (a.design_col, a.run_col):
            if col not in obs.columns:
                raise KeyError(f"[{name}] obs has no column {col!r}; columns: {list(obs.columns)[:40]}")
        design = obs[a.design_col].astype(int)
        counts = design.value_counts().sort_index()
        membership[name] = counts
        runs = obs[a.run_col].astype(str)
        n_prosp = int((runs == PROSPECTIVE_RUN).sum())
        if n_prosp:
            raise ValueError(f"[{name}] contains {n_prosp} {PROSPECTIVE_RUN} cells")
        mask = design.isin(holdout).values
        if a.keep_holdout:
            mask = np.zeros(len(design), bool)
        for d in holdout:
            n = int(counts.get(d, 0))
            removal.append({"stage": name, "design": d, "cells_removed": n})
            if n == 0:
                raise ValueError(f"[{name}] hold-out design {d} not found in the stage file")
        missing_cols = [c for c in PROTOCOL_COLUMNS if c not in obs.columns]
        bad = [c for c in missing_cols if c not in FILLABLE]
        if bad:
            raise KeyError(f"[{name}] protocol columns missing and not fillable: {bad}")
        info = {"file": path, "cells_before": int(A.n_obs), "cells_removed": int(mask.sum()),
                "cells_after": int(A.n_obs - mask.sum()), "n_designs_before": int(len(counts)),
                "n_designs_after": int(len(counts) - len(holdout)), "columns_zero_filled": missing_cols,
                "runs": sorted(runs.unique().tolist())}
        log.info(f"[{name}] {info}")

        if not a.check_only:
            train = A[~mask].copy()
            for c in missing_cols:
                train.obs[c] = 0.0
            left = set(train.obs[a.design_col].astype(int)) & set(holdout)
            if a.keep_holdout and left != set(holdout):
                raise AssertionError(f"[{name}] hold-out designs missing with --keep-holdout: {set(holdout) - left}")
            if left and not a.keep_holdout:
                raise AssertionError(f"[{name}] hold-out designs survive removal: {left}")
            (out / name).mkdir(parents=True, exist_ok=True)
            dest = out / name / "adata_train.h5ad"
            train.write_h5ad(dest)
            info["written"] = str(dest)
            log.info(f"[{name}] wrote {dest} ({train.n_obs} cells)")
            del train
        summary["stages"][name] = info
        last_file = path
        del A

    # test file: hold-out cells from the last (D4) stage file
    if not a.check_only and not a.keep_holdout:
        log.info(f"[test] reading {last_file}")
        A = ad.read_h5ad(last_file)
        mask = A.obs[a.design_col].astype(int).isin(holdout).values
        test = A[mask].copy()
        for c in [c for c in PROTOCOL_COLUMNS if c not in test.obs.columns]:
            test.obs[c] = 0.0
        (out / "test").mkdir(parents=True, exist_ok=True)
        dest = out / "test" / "adata_holdout.h5ad"
        test.write_h5ad(dest)
        summary["test"] = {"file": str(dest), "source": last_file, "cells": int(test.n_obs),
                           "cells_per_design": test.obs[a.design_col].astype(int).value_counts().sort_index()
                           .to_dict()}
        log.info(f"[test] wrote {dest} ({test.n_obs} cells)")

    # membership table and nesting check
    mem = pd.DataFrame(membership).fillna(0).astype(int)
    mem.index.name = "design"
    mem["holdout"] = mem.index.isin(holdout)
    summary["keep_holdout"] = bool(a.keep_holdout)
    mem.to_csv(out / "checks" / "stage_designs.csv")
    names = [n for n, _ in stages]
    nested = {f"{n1}<= {n2}": bool(set(membership[n1].index) <= set(membership[n2].index))
              for n1, n2 in zip(names, names[1:])}
    added = {n2: sorted(set(membership[n2].index) - set(membership[n1].index)) for n1, n2 in zip(names, names[1:])}
    summary["nested"] = nested
    summary["designs_added_per_stage"] = {names[0]: f"{len(membership[names[0]])} designs"} | added
    pd.DataFrame(removal).to_csv(out / "checks" / "holdout_removal.csv", index=False)
    json.dump(summary, open(out / "checks" / "summary.json", "w"), indent=2, default=str)
    log.info(f"nested: {nested}")
    log.info(f"designs added per stage: {summary['designs_added_per_stage']}")
    log.info(f"done -> {out}")


if __name__ == "__main__":
    main()
