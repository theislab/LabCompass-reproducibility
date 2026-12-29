"""Prepare the forward scoring of the R2 subsampling / loop-replay models.

Writes two files that R1.2v_evaluate_holdout.py consumes:

  models.json       every forward checkpoint on the corrected ladder, as
                    {arm: "<tag>_s<seed>", stage: "<step>", run_name, checkpoint}.
                    Seeds are listed separately rather than collapsed to the selected best:
                    at N116 two seeds were trained and picking the better of the two would
                    give that size an advantage the smaller sizes never had. Seed is a
                    replicate here, not a selection axis.

  nn_baseline_table_r2.csv
                    the nearest training design of each test design, per (tag, step), as
                    design, pool, stage, nearest, nn1. "Nearest" is the 1-NN in the log_max
                    design space, duplicate-parameter designs excluded and the LPHO015
                    harvest-day correction applied - the same definition R1.2v_nn_table.py
                    uses, reached by importing the same R1.2v_design_distances module.

                    This has to be recomputed rather than reused: the published table's pools
                    are the paper's stages, whereas every (tag, step) here trains on a different
                    subset, so the nearest training design differs.

The evaluator stores the baseline under arm "NN-<pool>"; with pool = tag its rows pair with the
model rows whose arm is "<tag>_s<seed>".
"""
import argparse
import importlib.util
import json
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
TAGS = ["N20_d0", "N20_d1", "N40_d0", "N40_d1", "N116_d0"]
STEPS = ["step0_screen", "step1_D1", "step2_D3", "step3_D3"]
TEST = [261, 262, 263, 264, 265, 266, 267, 268, 269, 276, 278]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--designs-csv", default=PF / "revisions/R1.1_donors/panel_candidates/all_wells/designs_parameters.csv")
    ap.add_argument("--lab-sheet", default=PF / "data/gdrive/LPHO015/LPHO015/LPHO015_cheatsheet_sample_info 1.xlsx")
    ap.add_argument("--out-dir", default=SUB / "scoring")
    a = ap.parse_args()
    out = Path(a.out_dir); out.mkdir(parents=True, exist_ok=True)

    # ---- models.json: one entry per trained checkpoint on the corrected ladder
    models = []
    for tag in TAGS:
        for step in STEPS:
            for summary in sorted((SUB / "checkpoints" / tag / step).glob("*/*_run_summary.json")):
                s = json.load(open(summary))
                seed = s["config"]["reproducibility"]["seed"]
                ck = s["checkpoint"]
                if not Path(ck).exists():
                    raise SystemExit(f"checkpoint missing for {tag}/{step}: {ck}")
                kept = Path(s["config"]["data"]["keep_designs_json"]).name
                if kept != f"{tag}_{step}.json":
                    raise SystemExit(f"{tag}/{step} trained on the wrong manifest: {kept}")
                models.append({"arm": f"{tag}_s{seed}", "stage": step,
                               "run_name": s["run_name"], "checkpoint": ck,
                               "tag": tag, "seed": int(seed), "step": step})
    if not models:
        raise SystemExit("no checkpoints found")
    (out / "models.json").write_text(json.dumps(models, indent=2))
    print(f"models.json: {len(models)} checkpoints")
    for tag in TAGS:
        print(f"   {tag}: " + ", ".join(f"{m['stage']}(s{m['seed']})" for m in models if m["tag"] == tag))

    # ---- nearest training design per (tag, step), in the published log_max space
    des = pd.read_csv(a.designs_csv).drop_duplicates("experiment_number").set_index("experiment_number").sort_index()
    lab = pd.read_excel(a.lab_sheet, sheet_name="Exp_id").iloc[:20].dropna(subset=["experiment_id"])
    for d, v in zip(lab["experiment_id"].astype(int), lab["days_of_culture"].astype(float)):
        if d in des.index and float(des.loc[d, "days_of_culture"]) != v:
            print(f"harvest-day correction {d}: {des.loc[d, 'days_of_culture']:g} -> {v:g}")
            des.loc[d, "days_of_culture"] = v
    P = des[dd.PARAMS].astype(float)
    F = dd.normalizations(P)["log_max"]
    D = pd.DataFrame(squareform(pdist(F.values)), index=P.index, columns=P.index)
    key = P.round(4).astype(str).agg("|".join, axis=1)

    rows = []
    for tag in TAGS:
        for step in STEPS:
            train = sorted(int(x) for x in json.loads((SUB / "manifests" / f"{tag}_{step}.json").read_text())["designs"])
            leak = sorted(set(train) & set(TEST))
            if leak:
                raise SystemExit(f"{tag}/{step}: test designs in training: {leak}")
            for d in TEST:
                p = [x for x in train if x != d and key[x] != key[d]]
                if not p:
                    raise SystemExit(f"{tag}/{step}: no candidate neighbour for {d}")
                v = D.loc[d, p].values
                rows.append({"design": d, "pool": tag, "stage": step,
                             "nearest": int(p[int(np.argmin(v))]), "nn1": float(v.min())})
    t = pd.DataFrame(rows)
    t.to_csv(out / "nn_baseline_table_r2.csv", index=False)
    print(f"\nnn_baseline_table_r2.csv: {len(t)} rows, "
          f"{t.nearest.nunique()} distinct neighbours, {t.nearest.nunique()} to load")
    print(t.groupby(["pool", "stage"])["nn1"].mean().unstack().round(3).to_string())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
