"""Print the exact hydra overrides of one submitit trial of an R1.2.v sweep, NUL-separated.

Used to re-run a single trial of an Arm A search unchanged (same sampled configuration) when its original
array task cannot finish in the wall time, e.g. because it was placed on a slow GPU. The launcher-only
overrides are dropped: the re-run is a single training, not a sweep.
"""

import argparse
import pickle
import sys

DROP_PREFIXES = ("+launcher=", "+hparams_search=", "hydra.")


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--submitit-dir", required=True, help="the trial's .submitit/<jobid>_<task> directory")
    a = ap.parse_args()
    import glob
    from pathlib import Path
    d = Path(a.submitit_dir)
    pkls = sorted(glob.glob(str(d / "*_result.pkl"))) or sorted(glob.glob(str(d / "*_submitted.pkl")))
    if not pkls:
        sys.exit(f"no result/submitted pickle in {d}")
    obj = pickle.load(open(pkls[0], "rb"))
    ret = obj[1] if isinstance(obj, tuple) else obj
    overrides = list(ret.overrides)
    keep = [o for o in overrides if not o.startswith(DROP_PREFIXES)]
    sys.stdout.write("\0".join(keep))


if __name__ == "__main__":
    main()
