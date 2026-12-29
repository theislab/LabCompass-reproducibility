"""List the designs held in each R1.2.v final-stage training file.

The final run's stage names do not match the paper's ladder (D1 = paper D1; D2 = paper D2.5, with D2 and
D2.5 merged; D3 = paper D3 + 259 + the loop-3 proposals 270-275). This script reads each stage's training
h5ad and prints the designs it actually contains, so the subsampling replay is built on verified contents
rather than on the launcher's comments. Read-only.
"""
import argparse
from pathlib import Path

import h5py
import numpy as np

R = Path("/ictstr01/home/icb/alessandro.palma/environment/collab-goettgens-SFC/project_folder/revisions/R1.2_v_fixed_config")
STAGES = [("armC/D1", R / "data_armC/D1/adata_train.h5ad"),
          ("armC/D2.5", R / "data_armC/D2.5/adata_train.h5ad"),
          ("armC/D4", R / "data_armC/D4/adata_train.h5ad"),
          ("final/D3", R / "data_final/D3/adata_train.h5ad")]


def designs(path):
    with h5py.File(path, "r") as f:
        obs = f["obs"]
        if "experiment_number" not in obs:
            return None, sorted(obs.keys())
        g = obs["experiment_number"]
        if isinstance(g, h5py.Group):                      # categorical
            cats = [c.decode() if isinstance(c, bytes) else c for c in g["categories"][:]]
            vals = sorted({int(float(c)) for c in cats})
        else:
            vals = sorted({int(v) for v in np.unique(g[:])})
        return vals, sorted(obs.keys())


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.parse_args()
    for name, p in STAGES:
        if not p.exists():
            print(f"--- {name}: MISSING {p}")
            continue
        try:
            d, keys = designs(p)
        except Exception as e:
            print(f"--- {name}: ERROR {type(e).__name__}: {e}")
            continue
        if d is None:
            print(f"--- {name}: no experiment_number; obs keys = {keys[:15]}")
            continue
        print(f"--- {name}: n_designs = {len(d)}")
        print(f"    {d}")


if __name__ == "__main__":
    main()
