"""R1.2.v - how far out of distribution are the hold-out designs?

Distance = Euclidean distance between design parameter vectors after the log_max normalisation used in
R1.2v_design_distances.py (designs with identical parameters are not counted as neighbours).
Reference: for every training design at D3, the distance to its nearest *other* training design
(leave-one-out); a test design whose nearest-neighbour distance lies inside this range is no further from the
training data than training designs are from each other.

Training pools: LPHO015 designs vs the arm C pool (screen hold-outs included); screen hold-outs vs the
arm A/B pool (they are held out there). Harvest days of LPHO015 from the lab cheatsheet, as in
R1.2v_stage_proximity.py. Writes design_distances/ood_holdout.{png,csv}.
"""
import argparse
import importlib.util
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.spatial.distance import pdist, squareform

sys.path.insert(0, "scripts/revisions")
spec = importlib.util.spec_from_file_location("dd", "scripts/revisions/R1.2v_design_distances.py")
dd = importlib.util.module_from_spec(spec)
spec.loader.exec_module(dd)

R = "project_folder/revisions/R1.2_v_fixed_config"
IN = "project_folder/revisions/R1.1_donors/panel_candidates/all_wells"
LAB = "project_folder/data/gdrive/LPHO015/LPHO015/LPHO015_cheatsheet_sample_info 1.xlsx"
ap = argparse.ArgumentParser()
ap.add_argument("--final", action="store_true",
                help="final version: stages D1, D2 (= paper D2.5), D3 (= paper D4 + 270-275); test = 261-269, 276, 278")
A = ap.parse_args()
STAGES = ["D1", "D2", "D2.5", "D3"]
TARGET = {261: "Mgk-Ery", 262: "Mgk-Ery", 263: "Mgk-Ery", 264: "EryPro", 265: "EryPro", 266: "EryPro",
          267: "CD16Mono", 268: "CD16Mono", 269: "CD16Mono", 270: "CD14Mono", 271: "CD14Mono",
          272: "CD16Mono", 273: "CD16Mono", 274: "Pre-ProB", 275: "Pre-ProB", 276: "control", 278: "control"}
COL = {"Mgk-Ery": "#9b2226", "EryPro": "#ca6702", "CD16Mono": "#005f73", "CD14Mono": "#0a9396",
       "Pre-ProB": "#6a4c93", "control": "#6c757d"}

des = pd.read_csv(f"{IN}/designs_parameters.csv").set_index("experiment_number").sort_index()
lab = pd.read_excel(LAB, sheet_name="Exp_id").iloc[:20].dropna(subset=["experiment_id"])
for d, v in zip(lab["experiment_id"].astype(int), lab["days_of_culture"].astype(float)):
    if d in des.index:
        des.loc[d, "days_of_culture"] = v
P = des[dd.PARAMS].astype(float)
F = dd.normalizations(P)["log_max"]
D = pd.DataFrame(squareform(pdist(F.values)), index=P.index, columns=P.index)
key = P.round(4).astype(str).agg("|".join, axis=1)

st = pd.read_csv(f"{R}/data/checks/stage_designs.csv")
hold = st.loc[st.holdout, "design"].astype(int).tolist()
pool_ab = {s: st.loc[st[s].notna() & (st[s] > 0) & ~st.holdout, "design"].astype(int).tolist() for s in STAGES}
pool_c = {s: st.loc[st[s].notna() & (st[s] > 0), "design"].astype(int).tolist() for s in STAGES}
test = sorted(TARGET)
NAME = "ood_holdout"
if A.final:   # merged stages; the loop-3 proposals are training data at D3
    LOOP3 = [270, 271, 272, 273, 274, 275]
    pool_c = {"D1": pool_c["D1"], "D2": pool_c["D2.5"],
              "D3": st.loc[st["D4"].notna() & (st["D4"] > 0), "design"].astype(int).tolist() + LOOP3}
    pool_ab = {k: [d for d in v if d not in hold] for k, v in pool_c.items()}
    STAGES = ["D1", "D2", "D3"]
    test = [261, 262, 263, 264, 265, 266, 267, 268, 269, 276, 278]
    NAME = "ood_final_testset"


def nn1(d, pool):
    p = [x for x in pool if x != d and key[x] != key[d]]
    return float(D.loc[d, p].min())


ref = pd.Series({d: nn1(d, pool_c["D3"]) for d in pool_c["D3"]})
rows = []
for d in test:
    rows.append({"design": d, "set": "LPHO015" if not A.final else "test (loop 4 + controls)", "target": TARGET[d],
                 **{f"nn1_{s}": nn1(d, pool_c[s]) for s in STAGES}})
for d in hold:
    rows.append({"design": d, "set": "screen hold-out", "target": "",
                 **{f"nn1_{s}": nn1(d, pool_ab[s]) for s in STAGES}})
t = pd.DataFrame(rows)
t["pct_of_training_D3"] = [100 * (ref < v).mean() for v in t["nn1_D3"]]
t["beyond_max_training_D3"] = t["nn1_D3"] > ref.max()
t.round(4).to_csv(f"{R}/design_distances/{NAME}.csv", index=False)

fig, (a1, a2) = plt.subplots(1, 2, figsize=(13, 5.6), gridspec_kw={"width_ratios": [1, 1.35]})
rng = np.random.default_rng(0)
a1.scatter(rng.uniform(-0.15, 0.15, len(ref)), ref, s=12, color="0.7")
for q in (0.5, 0.9):
    a1.axhline(ref.quantile(q), color="0.6", linestyle=":", linewidth=1)
    a1.text(2.45, ref.quantile(q), f"{int(q * 100)}th pct", fontsize=8, color="0.4", va="bottom", ha="right")
sh = t[t.set == "screen hold-out"]
a1.scatter(1 + rng.uniform(-0.15, 0.15, len(sh)), sh.nn1_D3, s=28, color="#669bbc")
lp = t[t.set != "screen hold-out"]
xs = 2 + rng.uniform(-0.15, 0.15, len(lp))
a1.scatter(xs, lp.nn1_D3, s=32, c=[COL[x] for x in lp.target])
for x, (_, r) in zip(xs, lp.iterrows()):
    a1.text(x + 0.07, r.nn1_D3, str(r.design), fontsize=7, va="center")
a1.set_xticks([0, 1, 2])
a1.set_xticklabels(["training designs\n(to nearest other)", "screen hold-out\n(n=9)", f"test set\n(n={len(lp)})"])
a1.set_ylabel("distance to nearest training design at D3\n(design parameters, log_max)")
a1.set_xlim(-0.5, 2.5)

lp = lp.sort_values("nn1_D3")
y = np.arange(len(lp))
for yi, (_, r) in zip(y, lp.iterrows()):
    a2.plot([r.nn1_D1, r.nn1_D3], [yi, yi], color="0.75", linewidth=1.5, zorder=1)
    a2.scatter(r.nn1_D1, yi, s=30, facecolor="white", edgecolor=COL[r.target], zorder=2)
    a2.scatter(r.nn1_D3, yi, s=34, color=COL[r.target], zorder=3)
a2.axvspan(0, ref.quantile(0.9), color="0.92", zorder=0)
a2.set_yticks(y)
a2.set_yticklabels([f"{d} ({tg})" for d, tg in zip(lp.design, lp.target)], fontsize=8)
a2.set_xlabel("distance to nearest training design (open = D1, filled = D3)")
a2.set_title("test designs; grey area = 90% of training designs", fontsize=10)
a1.set_title("How far are the test designs from the training data?", fontsize=10)
fig.tight_layout()
fig.savefig(f"{R}/design_distances/{NAME}.png", dpi=200)

print(f"training D3 (n={len(ref)}) nearest-other distance: median {ref.median():.3f}, "
      f"90th pct {ref.quantile(0.9):.3f}, max {ref.max():.3f}")
print(t[["design", "set", "target", "nn1_D1", "nn1_D3", "pct_of_training_D3", "beyond_max_training_D3"]]
      .round(3).to_string(index=False))
