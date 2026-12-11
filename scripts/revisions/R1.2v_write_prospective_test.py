"""Write the LPHO015 prospective test file for R1.2.v (designs 261-280).

These designs appear in no stage's training data: D4's training set stops at design 259, and the stage
files contain no LPHO015 cells at all (data/checks/summary.json, 'runs' per stage). They therefore serve
as a second, post-hoc hold-out requiring no retraining; see PROTOCOL.md, "Post-hoc addition".

The conditioning (the 15 protocol parameters) is taken from designs_parameters.csv, not from the AnnData
obs, because the LPHO015 obs carries the *recipe* day of culture rather than the day the wells were
actually harvested; designs_parameters.csv applies the harvest-day correction, and it is also the table
the design-space distances and bands were computed from. Any disagreement is logged per design and
written to checks/days_of_culture_correction.csv. Pass --obs-conditioning to keep the obs values instead.

Designs that replicate a training design exactly (identical in all 15 parameters) are excluded: the model
has seen that recipe since D1, so they carry no information about whether added data helps. With the
harvest days corrected these are 277 (= 205, and 247 from D2 on), 279 (= 210) and 280 (= 210). The
exclusion is computed, not hard-coded, and the designs dropped are logged and written to checks/.

Also writes bands_lpho015.csv (design, band, nn3 per stage, nn3 gain D1->D4, kind), the --bands-csv input
of R1.2v_evaluate_holdout.py. Reads the source read-only; writes only to --out-dir.
"""

import argparse
import json
import logging
from pathlib import Path

import anndata as ad
import numpy as np
import pandas as pd

log = logging.getLogger("R1.2v_prosp")
PROTOCOL_COLUMNS = ["gm-csf_[ng_ml]", "tpo_[ng_ml]", "sr1_[nm]", "um171_[nm]", "um729_[µm]",
                    "scf_[ng_ml]", "butyzamide_[nm]", "retinoic_acid_[µm]", "ldl_[ng_ml]",
                    "il3_[ng_ml]", "o2_[%]", "days_of_culture", "il7_[ng_ml]", "mcsf_[ng_ml]",
                    "ly_cocktail_[ul/well]"]
RUN = "LPHO015"
# 261-275 were proposed by the loop models; 276-280 are controls / repeats of earlier designs.
PROPOSED = list(range(261, 276))
CONTROL = list(range(276, 281))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--source", required=True, help="loop5 adata_full.h5ad")
    ap.add_argument("--designs", required=True, help="designs_parameters.csv (harvest-day corrected)")
    ap.add_argument("--lab-sheet", required=True,
                    help="LPHO015 cheatsheet; authoritative for the LPHO015 harvest days")
    ap.add_argument("--proximity", required=True, help="stage_proximity_holdout_candidates.csv")
    ap.add_argument("--stage-designs", required=True, help="data/checks/stage_designs.csv")
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--obs-conditioning", action="store_true",
                    help="keep the obs protocol values instead of the corrected designs_parameters ones")
    ap.add_argument("--keep-training-twins", action="store_true",
                    help="keep designs whose 15 parameters exactly match a training design (default: drop)")
    ap.add_argument("--check-only", action="store_true", help="read obs only, write the checks, no data")
    a = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    out = Path(a.out_dir)
    (out / "checks").mkdir(parents=True, exist_ok=True)

    des = pd.read_csv(a.designs).set_index("experiment_number").sort_index()
    # designs_parameters.csv (2026-11-27) carries a stale harvest day for design 280 (21; the cheatsheet
    # and the loop accounting both say 14, and the protocol name is "m3a_14"). The cheatsheet is the
    # source apply_harvest_days() reads, so take the LPHO015 days from it and log every correction.
    lab = pd.read_excel(a.lab_sheet, sheet_name="Exp_id").iloc[:20].dropna(subset=["experiment_id"])
    harvest = dict(zip(lab["experiment_id"].astype(int), lab["days_of_culture"].astype(float)))
    corrections = {d: (float(des.loc[d, "days_of_culture"]), v) for d, v in harvest.items()
                   if d in des.index and float(des.loc[d, "days_of_culture"]) != v}
    for d, (old, new) in sorted(corrections.items()):
        log.warning(f"harvest day corrected from the cheatsheet: design {d}: {old:g} -> {new:g}")
        des.loc[d, "days_of_culture"] = new
    if not corrections:
        log.info("designs_parameters.csv agrees with the cheatsheet on every LPHO015 harvest day")
    want = [d for d in PROPOSED + CONTROL if d in des.index]
    log.info(f"target designs ({len(want)}): {want}")
    missing = [d for d in PROPOSED + CONTROL if d not in des.index]
    if missing:
        log.warning(f"designs absent from {a.designs} and skipped: {missing}")

    # --- no stage may contain any of them
    st = pd.read_csv(a.stage_designs)
    overlap = sorted(set(st["design"].astype(int)) & set(want))
    if overlap:
        raise ValueError(f"designs present in a stage training file: {overlap}")
    log.info(f"verified: none of {len(want)} designs appears in any stage file ({a.stage_designs})")

    # --- drop designs that replicate a training design exactly
    stage_cols = [c for c in st.columns if c not in ("design", "holdout")]
    train = sorted(set(st.loc[~st["holdout"], "design"].astype(int)))
    key = des[PROTOCOL_COLUMNS].astype(float).round(4).astype(str).agg("|".join, axis=1)
    twins = {d: [x for x in train if x in key.index and key[x] == key[d]] for d in want}
    twins = {d: v for d, v in twins.items() if v}
    pd.DataFrame([{"design": d, "training_twins": " ".join(map(str, v))}
                  for d, v in sorted(twins.items())]).to_csv(out / "checks" / "training_twins.csv", index=False)
    if twins:
        for d, v in sorted(twins.items()):
            log.warning(f"design {d} exactly replicates training design(s) {v}"
                        f"{'' if a.keep_training_twins else ' -> excluded'}")
        if not a.keep_training_twins:
            want = [d for d in want if d not in twins]
    log.info(f"{len(want)} designs kept: {want}")

    log.info(f"reading {a.source}")
    A = ad.read_h5ad(a.source, backed="r")
    obs = A.obs
    obs["experiment_number"] = obs["experiment_number"].astype(int)
    runs = obs["experiment_id"].astype(str)
    mask = (runs == RUN).values & obs["experiment_number"].isin(want).values
    log.info(f"{A.n_obs} cells in the source; {int(mask.sum())} in {RUN} designs {want}")
    if not mask.sum():
        raise ValueError("no matching cells")
    found = sorted(obs.loc[mask, "experiment_number"].unique())
    if set(found) != set(want):
        log.warning(f"designs with no cells in the source: {sorted(set(want) - set(found))}")

    # --- conditioning: compare obs against the corrected table
    obs_cond = obs.loc[mask].groupby("experiment_number")[PROTOCOL_COLUMNS].first().astype(float)
    ref_cond = des.loc[found, PROTOCOL_COLUMNS].astype(float)
    diff = (obs_cond - ref_cond).abs()
    rows = []
    for d in found:
        for c in PROTOCOL_COLUMNS:
            if diff.loc[d, c] > 1e-6:
                rows.append({"design": d, "parameter": c, "obs_value": obs_cond.loc[d, c],
                             "designs_parameters_value": ref_cond.loc[d, c]})
    dd = pd.DataFrame(rows)
    dd.to_csv(out / "checks" / "days_of_culture_correction.csv", index=False)
    if len(dd):
        log.warning(f"\n{len(dd)} conditioning disagreements between obs and {a.designs}:\n"
                    f"{dd.to_string(index=False)}")
    else:
        log.info("obs conditioning agrees with designs_parameters.csv for every design and parameter")

    # --- bands
    prox = pd.read_csv(a.proximity).set_index("design")
    keep = [c for c in prox.columns if c.startswith(("nn1_", "nn3_", "nearest_", "band_"))]
    b = prox.loc[[d for d in found if d in prox.index], keep].copy()
    b["kind"] = ["proposed" if d in PROPOSED else "control" for d in b.index]
    b["band"] = b["band_D4"]
    b["gains_proximity"] = b["nn3_gain_D1_to_D4"] > 0.05 if "nn3_gain_D1_to_D4" in b else False
    b.reset_index().to_csv(out / "bands_lpho015.csv", index=False)
    log.info(f"\nbands:\n{b[['band', 'kind', 'nn3_D1', 'nn3_D4', 'gains_proximity']].round(3).to_string()}")
    log.info(f"designs whose nearest training data moves closer (> 0.05): "
             f"{sorted(b.index[b['gains_proximity']].tolist())}")

    summary = {"source": a.source, "run": RUN, "designs": [int(d) for d in found],
               "excluded_training_twins": {str(k): v for k, v in sorted(twins.items())}
                                          if not a.keep_training_twins else {},
               "proposed": [int(d) for d in found if d in PROPOSED],
               "control": [int(d) for d in found if d in CONTROL],
               "cells": int(mask.sum()),
               "cells_per_design": {str(int(k)): int(v) for k, v in
                                    obs.loc[mask, "experiment_number"].value_counts().sort_index().items()},
               "conditioning": "obs" if a.obs_conditioning else "designs_parameters.csv (harvest-day corrected)",
               "n_conditioning_disagreements": int(len(dd)),
               "harvest_day_corrections_from_cheatsheet": {str(k): {"designs_parameters": v[0],
                                                                    "cheatsheet": v[1]}
                                                           for k, v in corrections.items()},
               "verified_absent_from_stages": True}

    if not a.check_only:
        log.info("re-reading the source in memory and subsetting")
        S = ad.read_h5ad(a.source)[mask].copy()
        if not a.obs_conditioning:
            for c in PROTOCOL_COLUMNS:
                S.obs[c] = S.obs["experiment_number"].astype(int).map(ref_cond[c]).astype(float)
            log.info("conditioning columns overwritten from designs_parameters.csv")
        p = out / "adata_prospective.h5ad"
        S.write_h5ad(p)
        summary["file"] = str(p)
        summary["written_cells"] = int(S.n_obs)
        log.info(f"wrote {p}  ({S.n_obs} cells, {S.n_vars} markers)")

    json.dump(summary, open(out / "checks" / "summary.json", "w"), indent=1)
    log.info(f"summary -> {out / 'checks' / 'summary.json'}")


if __name__ == "__main__":
    main()
