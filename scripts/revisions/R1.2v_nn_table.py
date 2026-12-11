"""R1.2.v: nearest training design of every LPHO015 test design, per stage and training pool (NN baseline).

The nearest-neighbour baseline predicts a test design by the measured cells of its nearest training design.
"Nearest" is the 1-NN in the `log_max` design space used for the hold-out bands (R1.2v_design_distances.py),
excluding designs with identical parameters, exactly as in R1.2v_stage_proximity.py; the harvest-day
correction from the LPHO015 cheatsheet is applied in the same way.

Two training pools per stage:
  AB  stage training file without the nine screen hold-out designs (arms A and B);
  C   stage training file with them (arm C: frozen configuration, nine designs back in training).

Writes <out>: design, pool, stage, nearest, nn1. Reads design parameters only.
"""

import argparse
import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.spatial.distance import pdist, squareform

REPO = Path(__file__).resolve().parents[2]
spec = importlib.util.spec_from_file_location("dd", REPO / "scripts/revisions/R1.2v_design_distances.py")
dd = importlib.util.module_from_spec(spec)
spec.loader.exec_module(dd)
STAGES = ["D1", "D2", "D2.5", "D3", "D4"]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    pf = REPO / "project_folder"
    r = pf / "revisions/R1.2_v_fixed_config"
    ap.add_argument("--designs-csv", default=pf / "revisions/R1.1_donors/panel_candidates/all_wells/designs_parameters.csv")
    ap.add_argument("--lab-sheet", default=pf / "data/gdrive/LPHO015/LPHO015/LPHO015_cheatsheet_sample_info 1.xlsx")
    ap.add_argument("--stage-designs", default=r / "data/checks/stage_designs.csv")
    ap.add_argument("--bands-csv", default=r / "data/test_lpho015/bands_lpho015.csv")
    ap.add_argument("--out", default=r / "data/test_lpho015/nn_baseline_table.csv")
    ap.add_argument("--extra-stage", default=None, metavar="NAME=BASE+d1,d2,...",
                    help="add a stage for pool C made of stage BASE plus the listed designs (e.g. "
                         "D4b=D4+270,271,272,273,274,275); test designs among them are dropped from the test list")
    ap.add_argument("--final", action="store_true",
                    help="final version: pool C only, stages D1 (paper D1), D2 (paper D2.5), D3 (paper D4 + "
                         "270-275); test designs 261-269, 276, 278; writes nn_baseline_table_final.csv")
    a = ap.parse_args()

    des = pd.read_csv(a.designs_csv).set_index("experiment_number").sort_index()
    lab = pd.read_excel(a.lab_sheet, sheet_name="Exp_id").iloc[:20].dropna(subset=["experiment_id"])
    for d, v in zip(lab["experiment_id"].astype(int), lab["days_of_culture"].astype(float)):
        if d in des.index and float(des.loc[d, "days_of_culture"]) != v:
            print(f"harvest-day correction {d}: {des.loc[d, 'days_of_culture']:g} -> {v:g}")
            des.loc[d, "days_of_culture"] = v
    P = des[dd.PARAMS].astype(float)
    F = dd.normalizations(P)["log_max"]
    D = pd.DataFrame(squareform(pdist(F.values)), index=P.index, columns=P.index)
    key = P.round(4).astype(str).agg("|".join, axis=1)

    st = pd.read_csv(a.stage_designs)
    test = pd.read_csv(a.bands_csv)["design"].astype(int).tolist()
    extra = None
    if a.extra_stage:
        name, rest = a.extra_stage.split("=", 1)
        base, adds = rest.split("+", 1)
        extra = (name, base, [int(x) for x in adds.split(",")])
        test = [d for d in test if d not in extra[2]]
    rows = []
    if a.final:
        loop3 = [270, 271, 272, 273, 274, 275]
        pools = {"D1": st.loc[st["D1"].notna() & (st["D1"] > 0), "design"].astype(int).tolist(),
                 "D2": st.loc[st["D2.5"].notna() & (st["D2.5"] > 0), "design"].astype(int).tolist(),
                 "D3": st.loc[st["D4"].notna() & (st["D4"] > 0), "design"].astype(int).tolist() + loop3}
        for s, tr in pools.items():
            for d in [261, 262, 263, 264, 265, 266, 267, 268, 269, 276, 278]:
                p = [x for x in tr if x != d and key[x] != key[d]]
                v = D.loc[d, p].values
                rows.append({"design": d, "pool": "C", "stage": s, "nearest": int(p[int(np.argmin(v))]),
                             "nn1": float(v.min())})
        t = pd.DataFrame(rows)
        out = Path(a.out).with_name("nn_baseline_table_final.csv")
        t.to_csv(out, index=False)
        print(t.pivot_table(index="design", columns="stage", values="nearest").to_string())
        print("written", out)
        return
    for pool in ("AB", "C"):
        for s in STAGES:
            m = st[s].notna() & (st[s] > 0)
            if pool == "AB":
                m &= ~st["holdout"]
            tr = st.loc[m, "design"].astype(int).tolist()
            for d in test:
                p = [x for x in tr if x != d and key[x] != key[d]]
                v = D.loc[d, p].values
                rows.append({"design": d, "pool": pool, "stage": s.replace(".", "p"),
                             "nearest": int(p[int(np.argmin(v))]), "nn1": float(v.min())})
    if extra:
        name, base, adds = extra
        tr = st.loc[st[base].notna() & (st[base] > 0), "design"].astype(int).tolist() + adds
        for d in test:
            p = [x for x in tr if x != d and key[x] != key[d]]
            v = D.loc[d, p].values
            rows.append({"design": d, "pool": "C", "stage": name, "nearest": int(p[int(np.argmin(v))]),
                         "nn1": float(v.min())})
    t = pd.DataFrame(rows)
    # consistency with the bands file (pool AB is what the bands were built on)
    b = pd.read_csv(a.bands_csv).set_index("design")
    ab = t[(t.pool == "AB") & t.design.isin(b.index)]
    bad = [(r.design, r.stage) for r in ab.itertuples()
           if int(b.loc[r.design, f"nearest_{r.stage.replace('p', '.')}"]) != r.nearest]
    if bad:
        raise AssertionError(f"pool AB nearest designs differ from the bands file: {bad}")
    t.to_csv(a.out, index=False)
    w = t.pivot_table(index="design", columns=["pool", "stage"], values="nearest")
    print(w.to_string())
    diff = t.pivot_table(index=["design", "stage"], columns="pool", values="nearest")
    print("\ndesign/stage where a screen hold-out design becomes the nearest (pool C != AB):")
    print(diff[diff.AB != diff.C].to_string() if (diff.AB != diff.C).any() else "  none")
    print("written", a.out)


if __name__ == "__main__":
    main()
