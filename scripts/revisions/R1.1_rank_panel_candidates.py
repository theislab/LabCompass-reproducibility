"""Metrics table for ranking generated designs as multi-donor panel candidates (R1.1.iii).

Input: wells_composition_all.csv and designs_parameters.csv from R1.1_label_all_wells.py.
Output: an Excel workbook with one sheet per target and a definitions sheet.

Per candidate design and target population:
  - mean / SD / CV / lowest well of the target proportion across replicate wells
  - percentile of the design mean among all measured designs
  - fold over the base formulation (247) measured in the same run; for run LPHO015 the
    base harvested at the same day (276 = day 12, 277 = day 14, 278 = day 20)
  - selection category, number of non-zero ingredients, nearest earlier-measured design
    and its distance (Euclidean on standardised log1p design values)
Culture duration is reported but not used as a ranking criterion. Light computation only.
"""

import argparse

import numpy as np
import pandas as pd

TARGETS = {"MgkPro": ["prop_late_MgkPro"],
           "Mgk-Ery (MgkPro + MgkEryPro1 + MgkEryPro2 + EryPro)":
               ["prop_late_MgkPro", "prop_MgKEryPro1", "prop_MgKEryPro2", "prop_EryPro"],
           "EryPro": ["prop_EryPro"],
           "CD16Mono": ["prop_CD16Mono"]}
CANDIDATES = {"MgkPro": [239, 240, 248, 261, 262, 263],
              "Mgk-Ery (MgkPro + MgkEryPro1 + MgkEryPro2 + EryPro)": [239, 240, 248, 261, 262, 263],
              "EryPro": [241, 242, 249, 264, 265, 266],
              "CD16Mono": [267, 268, 269, 272, 273]}
CATEGORY = {239: "Loop 2, exploitative", 240: "Loop 2, exploratory", 248: "Loop 2, exploratory (held out)",
            241: "Loop 2, exploitative", 242: "Loop 2, exploratory", 249: "Loop 2, exploratory (held out)",
            261: "Loop 4, cluster 1", 262: "Loop 4, cluster 3", 263: "Loop 4, cluster 5",
            264: "Loop 4, cluster 1", 265: "Loop 4, cluster 2", 266: "Loop 4, cluster 5 (high TPO)",
            267: "Loop 4, cluster 1", 268: "Loop 4, cluster 3", 269: "Loop 4, cluster 4",
            272: "Loop 3, exploitative", 273: "Loop 3, exploratory"}
RUN_ORDER = {"LPHO03a": 1, "LPHO03b": 2, "JAR02": 3, "LPHO04": 4, "JAR03": 5, "LPHO05": 5,
             "LPHO012": 6, "LPHO014": 7, "LPHO015": 8}
NON_INGREDIENT = {"experiment_id", "o2_[%]", "days_of_culture", "days_in_recipe"}


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--wells", required=True)
    ap.add_argument("--designs", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()

    w = pd.read_csv(a.wells, index_col=0)
    dp = pd.read_csv(a.designs, index_col=0)
    ing = [c for c in dp.columns if c not in NON_INGREDIENT]
    space = [c for c in dp.columns if c not in {"experiment_id", "days_in_recipe"}]
    z = np.log1p(dp[space].astype(float))
    z = (z - z.mean()) / z.std(ddof=0)

    sheets = {}
    for target, cols in TARGETS.items():
        w["_t"] = w[cols].sum(axis=1)
        design_mean = w.groupby("experiment_number")["_t"].mean()
        pct = design_mean.rank(pct=True) * 100
        rows = []
        for d in CANDIDATES[target]:
            s = w.loc[w["experiment_number"] == d, "_t"]
            run, day = dp.loc[d, "experiment_id"], int(dp.loc[d, "days_of_culture"])
            base = {12: 276, 14: 277, 20: 278}.get(day) if run == "LPHO015" else (247 if run == "LPHO014" else None)
            bm = design_mean.get(base, np.nan) if base else np.nan
            earlier = [e for e in dp.index if RUN_ORDER[dp.loc[e, "experiment_id"]] < RUN_ORDER[run]]
            dist = np.sqrt(((z.loc[earlier] - z.loc[d]) ** 2).sum(axis=1))
            rows.append({
                "design": d, "selection": CATEGORY[d], "run": run,
                "harvest day (not a criterion)": day,
                "mean (%)": 100 * s.mean(), "SD (%)": 100 * s.std(), "CV": s.std() / s.mean() if s.mean() else np.nan,
                "lowest well (%)": 100 * s.min(), "n wells": len(s),
                "percentile among all 163 designs": pct[d],
                "same-run base control": base if base else "", "base mean (%)": 100 * bm,
                "fold over base": s.mean() / bm if bm and bm > 0 else np.nan,
                "n ingredients": int((dp.loc[d, ing].astype(float) > 0).sum()),
                "nearest earlier design": int(dist.idxmin()), "distance to it": dist.min(),
            })
        sheets[target] = pd.DataFrame(rows).round(3)
    top = {t: (w.assign(_t=w[c].sum(axis=1)).groupby("experiment_number")["_t"].mean()
               .sort_values(ascending=False).head(10) * 100).round(1) for t, c in TARGETS.items()}

    with pd.ExcelWriter(a.out, engine="openpyxl") as xw:
        pd.DataFrame({"Definitions": (__doc__ or "").strip().splitlines()}).to_excel(xw, sheet_name="README", index=False)
        for t, df in sheets.items():
            df.to_excel(xw, sheet_name=t.split(" ")[0][:28], index=False)
        pd.DataFrame({t: [f"{d}: {v}%" for d, v in s.items()] for t, s in top.items()}).to_excel(
            xw, sheet_name="Top10 all designs", index=False)
        for ws in xw.sheets.values():
            for col in ws.columns:
                ws.column_dimensions[col[0].column_letter].width = 18
            ws.column_dimensions["A"].width = 12 if ws.title != "README" else 110
    print(f"wrote {a.out}")


if __name__ == "__main__":
    main()
