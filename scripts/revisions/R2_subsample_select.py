"""Draw stratified, coverage-based subsamples of the initial screen for the loop-replay experiment.

Referee comment R2 (final point): how much experimentation would be required to train LabCompass without
prior knowledge? This script builds the training-set manifests for the replay that answers it: the initial
screen is shrunk to N designs, the loop additions are then replayed unchanged, and we ask at each loop
whether the designs we actually found are still recovered.

The screen is D1 minus the six Loop 1 designs 205-210, i.e. the paper's 116 initial conditions, with the
nine R1.2.v screen hold-outs kept in (as the final R1.2.v run did). Subsamples are stratified by run in
proportion to its size with a floor of two, because run is nearly confounded with harvest day here: a
uniform draw would delete whole runs at N=20 and the degradation would measure lost donor coverage rather
than lost design-space coverage. Within each run the designs are chosen by k-medoids (k-medoids++ seeding,
Lloyd updates) in the standardised log1p design space, so each subsample looks like a screen somebody
designed rather than one drawn out of a hat. Seeding is randomised per draw: there is no unique sensible
screen of N conditions, and the spread across draws is the quantity the claim rests on.

Stage ladder, matching the names the final R1.2.v run used (verified against the training files, not the
configs): step 0 = subsample only; step 1 = + 205-210 (= paper D1); step 2 = + 239-251 (= paper D2.5);
step 3 = + 252-259 and 270-275 (= paper D3 + 259 + the loop-3 proposals).

Writes one manifest per (N, draw, step) plus a summary table. Read-only on the inputs.
"""
import argparse
import json
import logging
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[2]
PF = REPO / "project_folder"
log = logging.getLogger("R2-subsample")

PARAMS = ["gm-csf_[ng_ml]", "tpo_[ng_ml]", "sr1_[nm]", "um171_[nm]", "um729_[µm]", "scf_[ng_ml]",
          "butyzamide_[nm]", "retinoic_acid_[µm]", "ldl_[ng_ml]", "il3_[ng_ml]", "o2_[%]",
          "days_of_culture", "il7_[ng_ml]", "mcsf_[ng_ml]", "ly_cocktail_[ul/well]"]
LOOP1 = list(range(205, 211))
STEPS = [
    ("step0_screen", [], "armC/D1"),
    ("step1_D1", LOOP1, "armC/D1"),
    # Loop 2 complete: 252-258 are the designs that introduce M-CSF and LY, and they are what
    # separates the paper's D3 (142) from D2.5 (135). The Loop 3 recipes this step must retrieve
    # (272, 273) both use those reagents, so a step trained on D2.5 cannot express them at all;
    # D3 is also the pool the real Loop 3 proposals came from. Hence the source is final/D3.
    ("step2_D3", LOOP1 + list(range(239, 259)), "final/D3"),
    ("step3_D3", LOOP1 + list(range(239, 260)) + list(range(270, 276)), "final/D3"),
]
TARGETS = {"step0_screen": [210],
           "step1_D1": [239, 240, 248, 241, 242, 249],
           "step2_D3": [272, 273],
           "step3_D3": [261, 263, 266, 267, 268]}
TEST_SET = list(range(261, 270)) + [276, 278]


def kmedoids(X, k, rng, n_iter=100):
    """k-medoids with k-medoids++ seeding and Lloyd-style updates; returns row indices of the medoids."""
    n = len(X)
    if k >= n:
        return list(range(n))
    D = np.sqrt(((X[:, None, :] - X[None, :, :]) ** 2).sum(-1))
    med = [int(rng.integers(n))]                                    # k-medoids++ seeding
    while len(med) < k:
        d2 = D[:, med].min(axis=1) ** 2
        d2[med] = 0.0
        med.append(int(rng.choice(n)) if d2.sum() <= 0 else int(rng.choice(n, p=d2 / d2.sum())))
    med = sorted(set(med))
    while len(med) < k:                                             # seeding can collide
        med = sorted(set(med) | {int(rng.choice([i for i in range(n) if i not in med]))})
    for _ in range(n_iter):
        lab = np.argmin(D[:, med], axis=1)
        new = []
        for j in range(len(med)):
            idx = np.where(lab == j)[0]
            new.append(med[j] if not len(idx) else int(idx[np.argmin(D[np.ix_(idx, idx)].sum(axis=1))]))
        new = sorted(set(new))
        while len(new) < k:
            new = sorted(set(new) | {int(rng.choice([i for i in range(n) if i not in new]))})
        if new == sorted(med):
            break
        med = new
    return sorted(med)


def allocate(counts, N, floor=2):
    """Proportional allocation per run with a floor, summing exactly to N."""
    raw = counts / counts.sum() * N
    a = np.maximum(floor, np.floor(raw)).astype(int)
    a = pd.Series(a, index=counts.index)
    a = a.clip(upper=counts)                                        # cannot take more than a run holds
    while a.sum() > N:
        cand = a[a > floor]
        if cand.empty:
            break
        a[(cand - raw[cand.index]).idxmax()] -= 1
    while a.sum() < N:
        head = (counts - a)
        cand = head[head > 0]
        if cand.empty:
            break
        a[(raw[cand.index] - a[cand.index]).idxmax()] += 1
    return a


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--designs-csv", default=PF / "revisions/R1.1_donors/panel_candidates/all_wells/designs_parameters.csv")
    ap.add_argument("--stage-designs", default=PF / "revisions/R1.2_v_fixed_config/data/checks/stage_designs.csv")
    ap.add_argument("--wells-absolute", default=PF / "revisions/absolute_counts/no_multiplier/wells_absolute.csv")
    ap.add_argument("--sizes", default="20,40,116")
    ap.add_argument("--draws", type=int, default=2)
    ap.add_argument("--seed", type=int, default=20261224)
    ap.add_argument("--out-dir", default=PF / "revisions/R2_subsampling")
    a = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    out = Path(a.out_dir); (out / "manifests").mkdir(parents=True, exist_ok=True)

    P = pd.read_csv(a.designs_csv).set_index("experiment_number")[PARAMS].astype(float).sort_index()
    st = pd.read_csv(a.stage_designs)
    d1 = sorted(int(x) for x in st.loc[st["D1"].notna() & (st["D1"] > 0), "design"])
    screen = [d for d in d1 if d not in LOOP1]
    if len(screen) != 116:
        raise SystemExit(f"expected 116 screen designs, got {len(screen)}")
    missing = [d for d in screen if d not in P.index]
    if missing:
        raise SystemExit(f"screen designs absent from the parameter table: {missing}")

    w = pd.read_csv(a.wells_absolute)
    run = pd.Series({d: w.loc[w.experiment_number == d, "experiment_id"].iloc[0] for d in screen})
    counts = run.value_counts().sort_index()
    log.info("screen pool n=%d; designs per run:\n%s", len(screen), counts.to_string())

    L = np.log1p(P.loc[screen])
    Z = ((L - L.mean()) / L.std().replace(0, 1.0)).values              # standardised log1p space
    Zi = {d: Z[i] for i, d in enumerate(screen)}

    sizes = [int(x) for x in a.sizes.split(",")]
    rows = []
    for N in sizes:
        alloc = allocate(counts, N)
        log.info("N=%d allocation: %s (total %d)", N, alloc.to_dict(), int(alloc.sum()))
        ndraw = 1 if N >= len(screen) else a.draws
        for draw in range(ndraw):
            rng = np.random.default_rng(a.seed + 1000 * N + draw)
            picked = []
            for r, k in alloc.items():
                members = sorted(run[run == r].index)
                Xr = np.stack([Zi[d] for d in members])
                picked += [members[i] for i in kmedoids(Xr, int(k), rng)]
            picked = sorted(picked)
            if len(picked) != N:
                raise SystemExit(f"N={N} draw={draw}: selected {len(picked)} designs, expected {N}")
            for step, added, source in STEPS:
                designs = sorted(set(picked) | set(added))
                tag = f"N{N}_d{draw}"
                man = {"tag": tag, "N": N, "draw": draw, "step": step, "source_stage": source,
                       "n_designs": len(designs), "designs": designs,
                       "subsample": picked, "added_designs": sorted(added),
                       "retrieval_targets": TARGETS[step], "test_set": TEST_SET,
                       "allocation": {k: int(v) for k, v in alloc.items()},
                       "selection": "kmedoids++ within run, standardised log1p",
                       "rng_seed": int(a.seed + 1000 * N + draw)}
                (out / "manifests" / f"{tag}_{step}.json").write_text(json.dumps(man, indent=2))
                leak = sorted(set(designs) & set(TEST_SET))
                if leak:
                    raise SystemExit(f"{tag}/{step}: test designs present in training: {leak}")
                tleak = sorted(set(designs) & set(TARGETS[step]))
                if tleak:
                    raise SystemExit(f"{tag}/{step}: retrieval targets present in training: {tleak}")
                rows.append({"tag": tag, "N": N, "draw": draw, "step": step, "source_stage": source,
                             "n_training_designs": len(designs),
                             "n_retrieval_targets": len(TARGETS[step])})
    t = pd.DataFrame(rows)
    t.to_csv(out / "subsample_summary.csv", index=False)
    log.info("\n%s", t.to_string(index=False))
    log.info("manifests written to %s", out / "manifests")

    # overlap between draws, as a sanity check that the randomised seeding really varies the subsample
    for N in sizes:
        if N >= len(screen):
            continue
        ms = [json.loads((out / "manifests" / f"N{N}_d{d}_step0_screen.json").read_text())["subsample"]
              for d in range(a.draws)]
        for i in range(len(ms)):
            for j in range(i + 1, len(ms)):
                ov = len(set(ms[i]) & set(ms[j]))
                log.info("N=%d draws %d/%d share %d of %d designs (%.0f%%)", N, i, j, ov, N, 100 * ov / N)


if __name__ == "__main__":
    main()
