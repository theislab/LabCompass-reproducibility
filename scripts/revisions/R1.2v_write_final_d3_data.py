"""R1.2.v final version: stage D3 training file = arm C D4 file + the loop-3 proposals measured in LPHO015.

Final stages: D1 = paper D1; D2 = paper D2.5 (D2 and D2.5 merged); D3 = paper D3 + 259 + 270-275 (loop-3 proposals, measured in LPHO015). The cells of 270-275 are taken from the
prospective test file (adata_prospective.h5ad), whose conditioning was already rebuilt from
designs_parameters.csv with the LPHO015 harvest days from the lab cheatsheet. The remaining LPHO015 designs
(loop-4 proposals 261-269 and controls 276, 278 = test set; twins 277, 279, 280 = excluded) are not added.
The inputs are only read.

Checks (written to <out-dir>/checks_D3.json; the job fails on any):
  - identical markers and obs columns in both files;
  - every added design present in the prospective file and absent from the D4 file;
  - designs of the output = designs of D4 + added designs, and no other LPHO015 design.
"""
import argparse
import json
from pathlib import Path

import anndata as ad
import numpy as np
import pandas as pd

LPHO015_DESIGNS = set(range(261, 281))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--base", required=True, help="data_armC/D4/adata_train.h5ad")
    ap.add_argument("--prospective", required=True, help="data/test_lpho015/adata_prospective.h5ad")
    ap.add_argument("--add", default="270,271,272,273,274,275")
    ap.add_argument("--out-dir", required=True, help="data_final/D3")
    a = ap.parse_args()
    out = Path(a.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    add = sorted(int(x) for x in a.add.split(","))

    base = ad.read_h5ad(a.base)
    pro = ad.read_h5ad(a.prospective, backed="r")
    if list(base.var_names) != list(pro.var_names):
        raise SystemExit("marker order differs")
    if list(base.obs.columns) != list(pro.obs.columns):
        raise SystemExit("obs columns differ")
    bd = set(base.obs["experiment_number"].astype(int))
    pd_ = pro.obs["experiment_number"].astype(int)
    missing = [d for d in add if d not in set(pd_)]
    clash = [d for d in add if d in bd]
    if missing or clash:
        raise SystemExit(f"added designs missing from prospective file: {missing}; already in base: {clash}")
    if bd & LPHO015_DESIGNS:
        raise SystemExit(f"base file already holds LPHO015 designs: {sorted(bd & LPHO015_DESIGNS)}")

    new = pro[np.where(pd_.isin(add).values)[0]].to_memory()
    PROTO = ["gm-csf_[ng_ml]", "tpo_[ng_ml]", "sr1_[nm]", "um171_[nm]", "um729_[µm]", "scf_[ng_ml]",
             "butyzamide_[nm]", "retinoic_acid_[µm]", "ldl_[ng_ml]", "il3_[ng_ml]", "o2_[%]", "days_of_culture",
             "il7_[ng_ml]", "mcsf_[ng_ml]", "ly_cocktail_[ul/well]"]
    before = new.obs[PROTO].astype(object).astype(float).values.copy()
    # make the added cells follow the base file's column types exactly (the two files can store a column as
    # categorical in one and numeric in the other; mixed-type categories cannot be written to h5ad)
    conv = []
    for c in base.obs.columns:
        bt = base.obs[c].dtype
        if isinstance(bt, pd.CategoricalDtype):
            bc = bt.categories
            vals = new.obs[c].astype(object)
            if bc.inferred_type in ("string", "mixed", "empty"):
                vals = vals.astype(str)
                # numeric values written as text must match the base spelling (e.g. "20.0" vs "20")
                spell = {}
                for x in bc:
                    try:
                        spell.setdefault(float(x), x)
                    except (TypeError, ValueError):
                        pass
                def fix(v):
                    try:
                        return spell.get(float(v), v)
                    except (TypeError, ValueError):
                        return v
                vals = vals.map(fix)
            else:
                vals = pd.to_numeric(vals).astype(bc.dtype)
            cats = bc.append(pd.Index(pd.unique(vals[~vals.isin(bc)])).astype(bc.dtype)) if (~vals.isin(bc)).any() else bc
            base.obs[c] = base.obs[c].cat.set_categories(cats)
            new.obs[c] = pd.Categorical(vals, categories=cats)
            if new.obs[c].isna().sum() != vals.isna().sum():
                raise SystemExit(f"column {c}: values lost when aligning categories")
            conv.append(c)
        elif new.obs[c].dtype != bt:
            new.obs[c] = new.obs[c].astype(object).astype(str).astype(bt) if bt == object else \
                pd.to_numeric(new.obs[c].astype(object)).astype(bt)
            conv.append(c)
    print("columns aligned to the base types:", conv)
    out_ad = ad.concat([base, new], join="outer", merge="first", uns_merge="first", index_unique=None)
    out_ad.obs_names_make_unique()
    after = out_ad.obs[PROTO].iloc[base.n_obs:].astype(object).astype(float).values
    if not np.allclose(before, after, equal_nan=True):
        raise SystemExit("protocol values of the added cells changed during type alignment")
    od = set(out_ad.obs["experiment_number"].astype(int))
    if od != bd | set(add):
        raise SystemExit(f"design set mismatch: extra {sorted(od - bd - set(add))}, missing {sorted(bd | set(add) - od)}")
    if (od & LPHO015_DESIGNS) != set(add):
        raise SystemExit("unexpected LPHO015 designs in output")

    cond_cols = ["experiment_number", "days_of_culture", "tpo_[ng_ml]", "mcsf_[ng_ml]", "ly_cocktail_[ul/well]"]
    summary = {"base": a.base, "prospective": a.prospective, "added": add,
               "cells_base": int(base.n_obs), "cells_added": int(new.n_obs), "cells_out": int(out_ad.n_obs),
               "n_designs_base": len(bd), "n_designs_out": len(od),
               "cells_per_added_design": {str(k): int(v) for k, v in
                                          new.obs["experiment_number"].astype(int).value_counts().sort_index().items()},
               "added_conditioning": new.obs[cond_cols].astype(str).drop_duplicates().to_dict("records")}
    out_ad.write_h5ad(out / "adata_train.h5ad")
    json.dump(summary, open(out / "checks_D3.json", "w"), indent=2)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
