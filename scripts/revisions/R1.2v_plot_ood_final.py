"""R1.2.v final experiment: do the test designs cover a range of distances from the training data?

Same distance as R1.2v_plot_ood.py --final (log_max design space, identical-parameter designs not counted as
neighbours, LPHO015 harvest days from the lab cheatsheet) and the same D3 training pool. Reads the table that
script writes (design_distances/ood_final_testset.csv) for the test designs and recomputes the training
reference. (A 2D MDS map was tried and dropped: it distorts these 15-D distances, e.g. 262, the farthest
test design, appeared next to its nearest training design.)

Panels:
  A  nearest-training-design distance at D3: training designs (to their nearest other training design) as
     the reference distribution, test designs 261-269 placed on it with their percentile; controls 276/278
     shown hollow;
  B  nearest-training-design distance per test design at D1, D2, D3.
Writes design_distances/ood_final_testset_v2.{png,svg}. Design parameters only, no cell data.
"""
import importlib.util

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.spatial.distance import pdist, squareform

spec = importlib.util.spec_from_file_location("dd", "scripts/revisions/R1.2v_design_distances.py")
dd = importlib.util.module_from_spec(spec)
spec.loader.exec_module(dd)

R = "project_folder/revisions/R1.2_v_fixed_config"
IN = "project_folder/revisions/R1.1_donors/panel_candidates/all_wells"
LAB = "project_folder/data/gdrive/LPHO015/LPHO015/LPHO015_cheatsheet_sample_info 1.xlsx"
TEST = [261, 262, 263, 264, 265, 266, 267, 268, 269]
CONTROLS = [276, 278]
LOOP3 = [270, 271, 272, 273, 274, 275]
TARGET = {261: "Mgk-Ery", 262: "Mgk-Ery", 263: "Mgk-Ery", 264: "EryPro", 265: "EryPro", 266: "EryPro",
          267: "CD16Mono", 268: "CD16Mono", 269: "CD16Mono", 276: "control", 278: "control"}
COL = {"Mgk-Ery": "#9b2226", "EryPro": "#ca6702", "CD16Mono": "#005f73", "control": "#6c757d"}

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
pool = st.loc[st["D4"].notna() & (st["D4"] > 0), "design"].astype(int).tolist() + LOOP3   # final D3 pool


def nn(d, p):
    p = [x for x in p if x != d and key[x] != key[d]]
    v = D.loc[d, p]
    return float(v.min()), int(v.idxmin())


ref = pd.Series({d: nn(d, pool)[0] for d in pool})
t = pd.read_csv(f"{R}/design_distances/ood_final_testset.csv")
t = t[t.design.isin(TEST + CONTROLS)].set_index("design")
assert np.allclose([nn(d, pool)[0] for d in t.index], t.nn1_D3, atol=1e-3), "pool differs from ood_final_testset.csv"
t["nearest_D3"] = [nn(d, pool)[1] for d in t.index]
t["pct"] = [100 * (ref < v).mean() for v in t.nn1_D3]

fig, (a1, a3) = plt.subplots(1, 2, figsize=(12.5, 5.6), gridspec_kw={"width_ratios": [1.15, 1.0], "wspace": 0.45})

# A: reference distribution and test designs
rng = np.random.default_rng(0)
a1.violinplot(ref, positions=[0], widths=0.7, showextrema=False)
a1.scatter(rng.uniform(-0.12, 0.12, len(ref)), ref, s=9, color="0.65", zorder=2)
for q, ls in ((0.5, ":"), (0.9, "--")):
    a1.axhline(ref.quantile(q), color="0.55", linestyle=ls, linewidth=0.9, zorder=1)
    a1.text(-0.45, ref.quantile(q), f"{int(q * 100)}th pct of training", fontsize=7, color="0.35", va="bottom")
a1.axhline(ref.max(), color="0.55", linestyle="-", linewidth=0.6)
a1.text(-0.45, ref.max(), "max of training", fontsize=7, color="0.35", va="bottom")
ts = t.sort_values("nn1_D3")
ys_lab = []
for d, r in ts.iterrows():
    ctrl = d in CONTROLS
    a1.scatter(1, r.nn1_D3, s=40, facecolor="white" if ctrl else COL[r.target], edgecolor=COL[r.target],
               linewidth=1.3, zorder=3)
    y = r.nn1_D3 if not ys_lab else max(r.nn1_D3, ys_lab[-1] + 0.045)   # de-overlap labels
    ys_lab.append(y)
    a1.annotate(f"{d}  ({r.pct:.0f}{'st' if round(r.pct) % 10 == 1 and round(r.pct) != 11 else 'th'} pct)", (1, r.nn1_D3), (1.12, y), fontsize=7, va="center",
                arrowprops=dict(arrowstyle="-", color="0.7", lw=0.5))
a1.set_xticks([0, 1])
a1.set_xticklabels([f"training\n(n={len(ref)}, to nearest\nother training design)", "test designs\n(hollow = control)"],
                   fontsize=8)
a1.set_xlim(-0.5, 2.0)
a1.set_ylabel("distance to nearest training design at D3\n(design parameters, log_max)")
a1.set_title("A  Distance of test designs to the D3 training data", fontsize=10, loc="left")

# C: per stage
tt = t.loc[[d for d in TEST + CONTROLS]].sort_values("nn1_D3")
y = np.arange(len(tt))
for yi, (d, r) in zip(y, tt.iterrows()):
    a3.plot([r.nn1_D1, r.nn1_D2, r.nn1_D3], [yi] * 3, color="0.8", lw=1.4, zorder=1)
    a3.scatter(r.nn1_D1, yi, s=26, facecolor="white", edgecolor=COL[r.target], zorder=2)
    a3.scatter(r.nn1_D3, yi, s=32, color=COL[r.target], zorder=3)
a3.axvspan(0, ref.quantile(0.5), color="0.93", zorder=0)
a3.axvspan(ref.quantile(0.5), ref.quantile(0.9), color="0.965", zorder=0)
a3.set_yticks(y)
a3.set_yticklabels([f"{d} ({r.target})" for d, r in tt.iterrows()], fontsize=8)
a3.set_xlabel("distance to nearest training design\n(open = D1, filled = D3)")
a3.set_title("B  Per stage (shading: 50% / 90% of training)", fontsize=10, loc="left")

fig.savefig(f"{R}/design_distances/ood_final_testset_v2.png", dpi=200, bbox_inches="tight")
fig.savefig(f"{R}/design_distances/ood_final_testset_v2.svg", bbox_inches="tight")
print(f"training D3 n={len(ref)}: median {ref.median():.3f}, 90th {ref.quantile(0.9):.3f}, max {ref.max():.3f}")
print(t[["target", "nn1_D1", "nn1_D3", "nearest_D3", "pct"]].round(3).sort_values("nn1_D3").to_string())
