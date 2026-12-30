"""Retrieval half of the R2 subsampling / loop-replay experiment.

The forward half asked how well a model trained on N designs predicts held-out designs.
This asks the question the referee actually posed: starting from a smaller screen, would
the loop still have proposed the recipes it proposed in reality?

At every rung of the ladder a set of designs was held out of the training manifest, and the
model trained on that manifest was asked to generate recipes for the same cell types the real
loop targeted next. Here each run's 50 candidates are compared with the designs that were in
fact made at that point:

  retrieval   distance from the held-out design to the closest candidate, in the published
              Fig. 3B metric (mean squared difference of log1p protocol parameters), with the
              same number expressed as a percentile of the pairwise distances inside that run's
              own training pool. A percentile near zero means the loop landed on the real recipe;
              a percentile near the pool's own spread means it did not.
  support     distance from each candidate to its nearest training recipe - how far the
              generator moves away from what it was shown. Read against retrieval: a run that
              scores well on retrieval while sitting on top of the training set has copied.
  yield       manual_filtering as the lab applied it, with the bounds taken from that run's own
              training pool (a lab with 20 designs has 20 designs' worth of bounds), and the
              per-cell-type proportion gates the published recipes themselves pass.
  diversity   distinct survivors and their mean pairwise distance.
  self-claim  the generator's own predicted target fraction. It is not evidence - the same model
              that proposed the recipe is scoring it - and is here only to be compared with the
              independent referee in R2_subsample_score_referee.py; the gap is the overconfidence.

Reads only candidates.csv files and the design table; writes only to --out-dir.
"""

import argparse
import importlib.util
import json
import logging
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.spatial.distance import pdist, squareform

REPO = Path(__file__).resolve().parents[2]
spec = importlib.util.spec_from_file_location("dd", REPO / "scripts/revisions/R1.2v_design_distances.py")
dd = importlib.util.module_from_spec(spec)
spec.loader.exec_module(dd)

PF = REPO / "project_folder"
SUB = PF / "revisions/R2_subsampling"
log = logging.getLogger("R2-subsample-retrieval")

TAGS = ["N20_d0", "N20_d1", "N40_d0", "N40_d1", "N116_d0"]

# Designs the real loop made next, by the rung that held them out and the cell type it asked for.
# "picked" marks the ones the paper carried forward as the proposal for that target; the others
# were generated against the same target in the same round and are scored too, so that retrieval
# is not graded only against the designs that happened to work.
TARGETS = {
    ("step0_screen", "late_MgkPro"): {"all": [210], "picked": [210]},
    ("step1_D1", "late_MgkPro"): {"all": [239, 240, 248], "picked": [239, 240, 248]},
    ("step1_D1", "EryPro"): {"all": [241, 242, 249], "picked": [241, 242, 249]},
    ("step2_D3", "CD16Mono"): {"all": [272, 273], "picked": [272, 273]},
    ("step3_D3", "late_MgkPro"): {"all": [261, 262, 263], "picked": [261, 263]},
    ("step3_D3", "EryPro"): {"all": [264, 265, 266], "picked": [266]},
    ("step3_D3", "CD16Mono"): {"all": [267, 268, 269], "picked": [267, 268]},
}

# Proportion gates for manual_filtering. 0.15 rejects every published recipe for CD16Mono, so the
# gate is set per cell type just below what the published designs of that target actually claimed.
PROP_GATE = {"late_MgkPro": 0.10, "EryPro": 0.10, "CD16Mono": 0.05, "CD14Mono": 0.05, "preProB": 0.10}
MARGIN_FRAC_BOUNDS = 0.5


def fig3b_matrix(L_a, L_b):
    """Published Fig. 3B distance: mean squared difference of log1p parameters. Rows of a vs rows of b."""
    d = L_a.values[:, None, :] - L_b.values[None, :, :]
    return (d ** 2).mean(-1)


def filtering_verdict(cand, bounds, gate, ct_prop_col):
    """manual_filtering's three gates, applied to one run's candidates; returns the reason per row.

    Reimplemented rather than imported because experiment_utils.manual_filtering wants a dict of
    per-cell-type frames and drops the rejected rows; the rejection breakdown is the point here.
    The thresholds and the order of the gates are the published ones.
    """
    v = pd.Series("pass", index=cand.index)
    v[(cand[ct_prop_col] < gate) & (v == "pass")] = "proportion_filter"
    ok = (cand["o2_[%]"] > 5) & (cand["o2_[%]"] < 25) & \
         (cand["days_of_culture"] > 12) & (cand["days_of_culture"] < 20)
    v[~ok & (v == "pass")] = "oxygen_days"
    for p in dd.PARAMS:
        lo, hi = bounds[p]
        inside = (cand[p] >= lo - abs(lo) * MARGIN_FRAC_BOUNDS) & (cand[p] <= hi + abs(hi) * MARGIN_FRAC_BOUNDS)
        v[~inside & (v == "pass")] = f"bounds_{p}"
    return v


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--designs-csv", default=PF / "revisions/R1.1_donors/panel_candidates/all_wells/designs_parameters.csv")
    ap.add_argument("--lab-sheet", default=PF / "data/gdrive/LPHO015/LPHO015/LPHO015_cheatsheet_sample_info 1.xlsx")
    ap.add_argument("--generated-dir", default=SUB / "generated")
    ap.add_argument("--manifest-dir", default=SUB / "manifests")
    ap.add_argument("--out-dir", default=SUB / "retrieval")
    ap.add_argument("--require-complete", action="store_true",
                    help="fail if any (tag, step, cell type) of the plan has no candidates.csv")
    a = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    out = Path(a.out_dir); out.mkdir(parents=True, exist_ok=True)

    des = pd.read_csv(a.designs_csv).drop_duplicates("experiment_number").set_index("experiment_number").sort_index()
    lab = pd.read_excel(a.lab_sheet, sheet_name="Exp_id").iloc[:20].dropna(subset=["experiment_id"])
    for d, v in zip(lab["experiment_id"].astype(int), lab["days_of_culture"].astype(float)):
        if d in des.index and float(des.loc[d, "days_of_culture"]) != v:
            log.info(f"harvest-day correction {d}: {des.loc[d, 'days_of_culture']:g} -> {v:g}")
            des.loc[d, "days_of_culture"] = v
    P = des[dd.PARAMS].astype(float)
    L = np.log1p(P)

    per_target, per_run, per_cand = [], [], []
    missing = []
    for tag in TAGS:
        for (step, ct), tg in TARGETS.items():
            runs = sorted((Path(a.generated_dir) / tag / step / ct).glob("*/candidates.csv"))
            if not runs:
                missing.append(f"{tag}/{step}/{ct}")
                continue
            if len(runs) > 1:
                log.warning(f"{tag}/{step}/{ct}: {len(runs)} runs, using the newest ({runs[-1].parent.name})")
            cand = pd.read_csv(runs[-1])
            Lc = np.log1p(cand[dd.PARAMS].astype(float))

            train = sorted(int(x) for x in json.loads(
                (Path(a.manifest_dir) / f"{tag}_{step}.json").read_text())["designs"])
            leak = sorted(set(train) & set(tg["all"]))
            if leak:
                raise SystemExit(f"{tag}/{step}/{ct}: retrieval targets inside the training manifest: {leak}")
            Lt = L.loc[train]
            pair = squareform(pdist(Lt.values) ** 2 / Lt.shape[1])[np.triu_indices(len(train), 1)]

            # support: every candidate to its nearest training recipe
            Dct = fig3b_matrix(Lc, Lt)
            support = Dct.min(1)
            nearest_train = [train[i] for i in Dct.argmin(1)]

            bounds = {p: (float(P.loc[train, p].min()), float(P.loc[train, p].max())) for p in dd.PARAMS}
            gate = PROP_GATE[ct]
            prop_col = f"{ct}_prop"
            verdict = filtering_verdict(cand, bounds, gate, prop_col)
            surv = verdict == "pass"

            # retrieval: each held-out design to the closest candidate, all and survivors only
            Dtc = fig3b_matrix(L.loc[tg["all"]], Lc)
            for k, d in enumerate(tg["all"]):
                row = {"tag": tag, "step": step, "cell_type": ct, "target_design": d,
                       "picked": d in tg["picked"], "n_train": len(train), "n_candidates": len(cand),
                       "min_dist": float(Dtc[k].min()),
                       "closest_candidate": int(cand["sample_id"].iloc[int(Dtc[k].argmin())]),
                       "percentile_of_training_pairs": float(100 * (pair < Dtc[k].min()).mean()),
                       "median_training_pair": float(np.median(pair)),
                       "nn1_in_training": float(fig3b_matrix(L.loc[[d]], Lt).min()),
                       "nearest_training_design": int(train[int(fig3b_matrix(L.loc[[d]], Lt).argmin())])}
                if surv.any():
                    sub = Dtc[k][surv.values]
                    row["min_dist_survivors"] = float(sub.min())
                    row["percentile_survivors"] = float(100 * (pair < sub.min()).mean())
                else:
                    row["min_dist_survivors"] = np.nan
                    row["percentile_survivors"] = np.nan
                per_target.append(row)

            # per-run summary
            br = verdict.value_counts().to_dict()
            srec = {"tag": tag, "step": step, "cell_type": ct, "n_train": len(train),
                    "n_candidates": len(cand), "n_survivors": int(surv.sum()),
                    "prop_gate": gate, "run_dir": str(runs[-1].parent),
                    "self_prop_mean": float(cand[prop_col].mean()),
                    "self_prop_max": float(cand[prop_col].max()),
                    "self_prop_mean_survivors": float(cand.loc[surv, prop_col].mean()) if surv.any() else np.nan,
                    "support_median": float(np.median(support)),
                    "support_min": float(support.min()),
                    "median_training_pair": float(np.median(pair))}
            for reason in ["proportion_filter", "oxygen_days"]:
                srec[f"rej_{reason}"] = int(br.get(reason, 0))
            srec["rej_bounds"] = int(sum(v for k_, v in br.items() if k_.startswith("bounds_")))
            srec["rej_bounds_which"] = ";".join(sorted(
                f"{k_[len('bounds_'):]}:{v}" for k_, v in br.items() if k_.startswith("bounds_")))
            if surv.sum() > 1:
                Ls = Lc[surv.values]
                dsurv = pdist(Ls.values) ** 2 / Ls.shape[1]
                srec["n_distinct_survivors"] = int(Ls.round(6).drop_duplicates().shape[0])
                srec["mean_pairwise_survivors"] = float(dsurv.mean())
            else:
                srec["n_distinct_survivors"] = int(surv.sum())
                srec["mean_pairwise_survivors"] = np.nan
            per_run.append(srec)

            # every candidate, for the referee to score and for any later plot
            c = cand[["sample_id"] + dd.PARAMS].copy()
            c.insert(0, "cell_type", ct); c.insert(0, "step", step); c.insert(0, "tag", tag)
            c["self_prop"] = cand[prop_col].values
            c["loss"] = cand["loss"].values
            c["filtering_step"] = verdict.values
            c["support"] = support
            c["nearest_training_design"] = nearest_train
            per_cand.append(c)

    if missing:
        msg = f"{len(missing)} planned runs have no candidates.csv: {', '.join(missing)}"
        if a.require_complete:
            raise SystemExit(msg)
        log.warning(msg)
    if not per_run:
        raise SystemExit("no candidates.csv found at all")

    T = pd.DataFrame(per_target); R = pd.DataFrame(per_run); C = pd.concat(per_cand, ignore_index=True)
    T.to_csv(out / "retrieval_by_target.csv", index=False)
    R.to_csv(out / "generation_summary.csv", index=False)
    C.to_csv(out / "candidates_all.csv", index=False)

    log.info("\n== retrieval: distance from the real design to the closest candidate (Fig. 3B metric) ==")
    log.info(T.pivot_table(index=["step", "cell_type", "target_design"], columns="tag",
                           values="min_dist").round(4).to_string())
    log.info("\n== the same number as a percentile of that run's own training-pair distances ==")
    log.info(T.pivot_table(index=["step", "cell_type", "target_design"], columns="tag",
                           values="percentile_of_training_pairs").round(2).to_string())
    log.info("\n== survivors of manual_filtering (of %d candidates) ==" % R.n_candidates.max())
    log.info(R.pivot_table(index=["step", "cell_type"], columns="tag", values="n_survivors").to_string())
    log.info("\n== support: median distance from a candidate to its nearest training recipe ==")
    log.info(R.pivot_table(index=["step", "cell_type"], columns="tag", values="support_median").round(4).to_string())
    log.info(f"\nwrote {out}/retrieval_by_target.csv ({len(T)} rows), generation_summary.csv ({len(R)}), "
             f"candidates_all.csv ({len(C)})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
