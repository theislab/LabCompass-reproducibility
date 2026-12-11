import sys, numpy as np, pandas as pd
sys.path.insert(0, "scripts/revisions")
import importlib.util
spec = importlib.util.spec_from_file_location("dd", "scripts/revisions/R1.2v_design_distances.py")
dd = importlib.util.module_from_spec(spec); spec.loader.exec_module(dd)
from scipy.spatial.distance import pdist, squareform

IN = "project_folder/revisions/R1.1_donors/panel_candidates/all_wells"
LAB = "project_folder/data/gdrive/LPHO015/LPHO015/LPHO015_cheatsheet_sample_info 1.xlsx"
des = pd.read_csv(f"{IN}/designs_parameters.csv").set_index("experiment_number").sort_index()

# designs_parameters.csv (written 2026-11-27) carries a stale harvest day for design 280 (21; the lab
# cheatsheet and the loop accounting both say 14). Take the LPHO015 harvest days from the cheatsheet,
# which is the source apply_harvest_days() reads, and report every correction.
lab = pd.read_excel(LAB, sheet_name="Exp_id").iloc[:20].dropna(subset=["experiment_id"])
harvest = dict(zip(lab["experiment_id"].astype(int), lab["days_of_culture"].astype(float)))
fixed = {d: (float(des.loc[d, "days_of_culture"]), v) for d, v in harvest.items()
         if d in des.index and float(des.loc[d, "days_of_culture"]) != v}
if fixed:
    print("harvest-day corrections applied from the lab cheatsheet (design: csv -> cheatsheet):")
    for d, (old, new) in sorted(fixed.items()):
        print(f"  {d}: {old:g} -> {new:g}")
    for d, (_, new) in fixed.items():
        des.loc[d, "days_of_culture"] = new
else:
    print("no harvest-day corrections needed")

P = des[dd.PARAMS].astype(float)
F = dd.normalizations(P)["log_max"]
D = pd.DataFrame(squareform(pdist(F.values)), index=P.index, columns=P.index)

stages = pd.read_csv("project_folder/revisions/R1.2_v_fixed_config/data/checks/stage_designs.csv")
train = {s: stages.loc[stages[s].notna() & (stages[s] > 0) & ~stages["holdout"], "design"].astype(int).tolist()
         for s in ["D1", "D2", "D2.5", "D3", "D4"]}
for s, v in train.items():
    print(f"{s}: {len(v)} training designs, max={max(v)}")

holdout = stages.loc[stages["holdout"], "design"].astype(int).tolist()
inregion = [d for d in range(261, 281) if d in P.index]
print("\nscreen hold-out:", holdout)
print("in-region candidates:", inregion)

# identical-parameter mask, as in the band construction
key = P.round(4).astype(str).agg("|".join, axis=1)

def nn(d, pool, k=3):
    p = [x for x in pool if x != d and key[x] != key[d]]
    v = np.sort(D.loc[d, p].values)
    return v[0], v[:k].mean(), p[int(np.argmin(D.loc[d, p].values))]

rows = []
for grp, ds in [("in-region (LPHO015)", inregion), ("screen hold-out", holdout)]:
    for d in ds:
        r = {"group": grp, "design": d}
        for s in train:
            n1, n3, near = nn(d, train[s])
            r[f"nn1_{s}"] = n1; r[f"nn3_{s}"] = n3; r[f"nearest_{s}"] = near
        rows.append(r)
t = pd.DataFrame(rows).set_index("design")

# band cut-offs: tertiles of nn3 within the D4 training pool (leave-one-out)
pool_nn3 = pd.Series({d: nn(d, train["D4"])[1] for d in train["D4"]})
q = pool_nn3.quantile([1/3, 2/3]).values
print(f"\nD4-pool nn3 tertiles: near < {q[0]:.3f} <= medium < {q[1]:.3f} <= far")
t["band_D4"] = pd.cut(t["nn3_D4"], [-np.inf, q[0], q[1], np.inf], right=False, labels=["near","medium","far"])
t["nn3_gain_D1_to_D4"] = t["nn3_D1"] - t["nn3_D4"]

pd.set_option("display.width", 250)
cols = ["group","nn3_D1","nn3_D4","nn3_gain_D1_to_D4","band_D4","nearest_D4","nn1_D4"]
print("\n" + t[cols].round(3).to_string())
print("\nmedian nn3_D4 by group:\n", t.groupby("group")["nn3_D4"].describe().round(3).to_string())
print("\nband counts:\n", pd.crosstab(t["group"], t["band_D4"]).to_string())
t.round(4).to_csv("/tmp/claude-145861/s/449446698069/scratchpad/nn_inregion.csv")
