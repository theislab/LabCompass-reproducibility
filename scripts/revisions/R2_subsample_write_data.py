"""Write the per-(subsample, step) training files for the loop-replay experiment.

Takes the manifests from R2_subsample_select.py and, for each, filters the corresponding R1.2.v stage
training file down to the designs the manifest lists. The stage files are only read.

Source stages, as the final R1.2.v run defined them (verified against the files themselves, not the configs):
  armC/D1    122 designs = the 116-design screen + the Loop 1 designs 205-210
  armC/D2.5  135 designs = + the Loop 2 proposals 239-251
  final/D3   149 designs = + 252-259 and the Loop 3 proposals 270-275

Each source is read once and all of its subsets are written from that one read, because the files are
38-52 GB. Where a manifest asks for exactly the designs the source already holds - which happens at N=116
for steps 1 to 3 - the output is a symlink to the existing file instead of a 40 GB copy.

Checks per output (written to <out-dir>/checks/<tag>_<step>.json; the job fails on any):
  - the designs in the written file equal the manifest's design list;
  - no test design (261-269, 276, 278) and no retrieval target for that step is present;
  - the cell count is positive and every manifest design contributed cells.
"""
import argparse
import json
import logging
from pathlib import Path

import anndata as ad
import numpy as np
import pandas as pd

log = logging.getLogger("R2-subdata")
TEST_SET = set(range(261, 270)) | {276, 278}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--manifest-dir", required=True)
    ap.add_argument("--source", required=True, choices=["armC/D1", "armC/D2.5", "final/D3"],
                    help="process only the manifests whose source_stage is this one")
    ap.add_argument("--source-path", required=True, help="that stage's adata_train.h5ad")
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--skip-existing", action="store_true")
    a = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")

    md = Path(a.manifest_dir)
    out = Path(a.out_dir)
    (out / "checks").mkdir(parents=True, exist_ok=True)
    mans = []
    for p in sorted(md.glob("*.json")):
        m = json.loads(p.read_text())
        if m["source_stage"] == a.source:
            mans.append(m)
    if not mans:
        raise SystemExit(f"no manifests with source_stage={a.source} in {md}")
    log.info("%d manifests to write from %s", len(mans), a.source)

    todo = []
    for m in mans:
        dest_dir = out / f"{m['tag']}" / m["step"]
        dest = dest_dir / "adata_train.h5ad"
        if a.skip_existing and (dest.exists() or dest.is_symlink()):
            log.info("%s/%s already present, skipped", m["tag"], m["step"])
            continue
        todo.append((m, dest_dir, dest))
    if not todo:
        log.info("nothing to do")
        return

    log.info("reading %s", a.source_path)
    A = ad.read_h5ad(a.source_path)
    nums = A.obs["experiment_number"].astype(int)
    have = sorted(set(nums))
    log.info("source holds %d designs, %d cells", len(have), A.n_obs)

    for m, dest_dir, dest in todo:
        want = sorted(m["designs"])
        missing = [d for d in want if d not in set(have)]
        if missing:
            raise SystemExit(f"{m['tag']}/{m['step']}: designs absent from {a.source}: {missing}")
        dest_dir.mkdir(parents=True, exist_ok=True)
        if set(want) == set(have):
            if dest.exists() or dest.is_symlink():
                dest.unlink()
            dest.symlink_to(Path(a.source_path).resolve())
            n_cells, written = A.n_obs, "symlink to the full stage file"
            got = have
        else:
            mask = nums.isin(want).values
            sub = A[mask].copy()
            sub.write_h5ad(dest)
            n_cells, written = sub.n_obs, "subset"
            got = sorted(set(sub.obs["experiment_number"].astype(int)))
            del sub
        if got != want:
            raise SystemExit(f"{m['tag']}/{m['step']}: written designs != manifest "
                             f"(missing {sorted(set(want)-set(got))}, extra {sorted(set(got)-set(want))})")
        leak = sorted(set(got) & TEST_SET)
        tleak = sorted(set(got) & set(m["retrieval_targets"]))
        if leak or tleak:
            raise SystemExit(f"{m['tag']}/{m['step']}: leakage - test {leak}, targets {tleak}")
        if n_cells <= 0:
            raise SystemExit(f"{m['tag']}/{m['step']}: no cells written")
        chk = {"tag": m["tag"], "step": m["step"], "source_stage": a.source,
               "source_path": str(a.source_path), "written": written, "path": str(dest),
               "n_designs": len(got), "n_cells": int(n_cells), "designs": got,
               "test_designs_present": leak, "retrieval_targets_present": tleak}
        (out / "checks" / f"{m['tag']}_{m['step']}.json").write_text(json.dumps(chk, indent=2))
        log.info("%s/%s: %s, %d designs, %d cells -> %s",
                 m["tag"], m["step"], written, len(got), n_cells, dest)
    log.info("done")


if __name__ == "__main__":
    main()
