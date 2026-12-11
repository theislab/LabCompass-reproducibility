"""Write the classifier training file without the hold-out designs (R1.2.v).

The evaluation classifier (easy-monkey-341) was trained on derived/loop1_annotated_500k.h5ad, which contains
the nine hold-out designs. This writes the same file with their cells removed, so that a classifier with the
same configuration can be retrained without them. The original is only read. Fails if a hold-out design is
missing from the source or survives removal. Writes <out-dir>/adata_train.h5ad and <out-dir>/summary.json.
"""

import argparse
import json
from pathlib import Path

import anndata as ad


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--source", required=True)
    ap.add_argument("--holdout-json", required=True)
    ap.add_argument("--design-col", default="experiment_number")
    ap.add_argument("--out-dir", required=True)
    a = ap.parse_args()
    out = Path(a.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    holdout = sorted(int(d) for d in json.load(open(a.holdout_json))["held_out"])

    A = ad.read_h5ad(a.source)
    design = A.obs[a.design_col].astype(int)
    counts = design.value_counts()
    missing = [d for d in holdout if counts.get(d, 0) == 0]
    if missing:
        raise ValueError(f"hold-out designs not in the source: {missing}")
    mask = design.isin(holdout).values
    train = A[~mask].copy()
    left = set(train.obs[a.design_col].astype(int)) & set(holdout)
    if left:
        raise AssertionError(f"hold-out designs survive removal: {left}")
    dest = out / "adata_train.h5ad"
    train.write_h5ad(dest)
    summary = {"source": a.source, "written": str(dest), "holdout": holdout,
               "cells_before": int(A.n_obs), "cells_removed": int(mask.sum()), "cells_after": int(train.n_obs),
               "designs_before": int(len(counts)), "designs_after": int(train.obs[a.design_col].nunique()),
               "cells_removed_per_design": {d: int(counts[d]) for d in holdout},
               "cell_types_after": train.obs["cell_type"].astype(str).value_counts().to_dict()}
    json.dump(summary, open(out / "summary.json", "w"), indent=2)
    print(json.dumps({k: v for k, v in summary.items() if k != "cell_types_after"}, indent=2))


if __name__ == "__main__":
    main()
