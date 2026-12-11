"""Complete accounting of the conditions evaluated in each loop, with outcome and data provenance.

Referee request: present a complete accounting of the conditions evaluated in each loop, including unsuccessful
targets and generated conditions, and indicate which outcomes were available during training, configuration
selection and final evaluation.

One row per design (all 163 measured designs), with:
  - loop, run, selection category, harvest day, number of wells (design crosswalk);
  - the target cell type of generated designs and the achieved target fraction (mean over wells);
  - the same-run comparator: the base and control designs measured in the same run, matched on harvest day
    where possible, and their fraction for the same target. No success/failure verdict is given: the achieved
    fraction is reported next to what the comparator reached in the same run, because fractions are not
    comparable across runs and harvest days;
  - membership of the design in each loop model's training data file. The paper's searches used an
    in-distribution split (random 30% of training cells for validation), so a design in a training file was
    also available, through its cells, to configuration selection for that loop; there is no separate column;
  - final evaluation: designs held out of a model update and evaluated as such (248-251 for Loop 1 -> 2;
    the 9 R1.2.v hold-out designs).
Target fractions are classifier labels from the absolute-counts table; Mgk-Ery is the five-label Mgk-Ery
lineage as in the paper. Writes an Excel workbook to --out-dir.
"""

import argparse
from pathlib import Path

import h5py
import numpy as np
import pandas as pd

LOOP_FILES = [("loop0", "loop0/adata_full.h5ad"), ("loop1", "loop1/adata_full.h5ad"),
              ("loop2", "loop2/replicate/adata_full.h5ad"), ("loop2.5", "loop2p5/replicate/adata_full.h5ad"),
              ("loop3", "loop3/replicate/adata_full.h5ad"), ("loop4", "loop4/replicate/adata_full.h5ad"),
              ("loop5", "loop5/adata_full.h5ad")]
TARGET_LABELS = {"MgkPro": ["late_MgkPro"], "EryPro": ["EryPro"], "pHSC": ["HSCs"], "Pre-ProB": ["preProB"],
                 "CD16Mono": ["CD16Mono"], "CD14Mono": ["CD14Mono"],
                 "Mgk-Ery": ["MgKEryPro1", "late_MgkPro", "EryPro", "MgKEryPro2", "MPP_MgkEry"]}
HELD_OUT_UPDATE = {248, 249, 250, 251}
R12V_HOLDOUT = {43, 53, 107, 128, 129, 163, 1090, 1147, 1189}


def target_of(cat):
    if not isinstance(cat, str) or not cat.startswith("Generated"):
        return ""
    for t in sorted(TARGET_LABELS, key=len, reverse=True):
        if f"{t} target" in cat:
            return t
    return ""


def designs_in(path):
    with h5py.File(path, "r") as f:
        g = f["obs"]["experiment_number"]
        if isinstance(g, h5py.Group):          # categorical
            cats = g["categories"][:]
            codes = np.unique(g["codes"][:])
            vals = cats[codes[codes >= 0]]
        else:
            vals = np.unique(g[:])
    vals = [v.decode() if isinstance(v, bytes) else v for v in vals]
    return {int(float(v)) for v in vals}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--crosswalk", required=True)
    ap.add_argument("--wells-absolute", required=True)
    ap.add_argument("--loops-dir", required=True)
    ap.add_argument("--out-dir", required=True)
    a = ap.parse_args()
    out = Path(a.out_dir)
    out.mkdir(parents=True, exist_ok=True)

    d = pd.read_excel(a.crosswalk, sheet_name="Designs")
    d = d[["design", "loop", "run (experiment_id)", "selection category", "days of culture (harvest)", "n wells"]]
    w = pd.read_csv(a.wells_absolute)
    w = w[w.excluded.fillna("") == ""]
    props = w.groupby("experiment_number")[[c for c in w.columns if c.startswith("prop_")]].mean()

    member = {}
    for name, rel in LOOP_FILES:
        p = Path(a.loops_dir) / rel
        member[name] = designs_in(p) if p.exists() else None
        print(name, "missing" if member[name] is None else f"{len(member[name])} designs")
    names = [n for n, _ in LOOP_FILES if member[n] is not None]
    for n1, n2 in zip(names, names[1:]):
        if not member[n1] <= member[n2]:
            print(f"WARNING: {n1} not nested in {n2}: {sorted(member[n1] - member[n2])}")

    d["target"] = d["selection category"].map(target_of)
    def frac(design, t):
        if not t or design not in props.index:
            return np.nan
        return float(props.loc[design, [f"prop_{l}" for l in TARGET_LABELS[t]]].sum())
    d["achieved_target_fraction"] = [frac(x, t) for x, t in zip(d.design, d.target)]
    d["predicted_target_fraction"] = np.nan   # not on disk; to be filled from the generation runs

    # same-run comparator: the base and control designs of the run, matched on harvest day where possible
    d["is_comparator"] = d["selection category"].fillna("").str.startswith(("Base design", "Control"))
    rows = []
    for i, r in d.iterrows():
        prev = [n for n in names if r.design not in member[n]]
        first_in = next((n for n in names if r.design in member[n]), "")
        rec = {"previous_training_data": prev[-1] if prev else "", "first_in_training_data": first_in}
        if r.target:
            same_run = d[d.is_comparator & (d["run (experiment_id)"] == r["run (experiment_id)"])]
            same_day = same_run[same_run["days of culture (harvest)"] == r["days of culture (harvest)"]]
            comp, matched = (same_day, "run and harvest day") if len(same_day) else (same_run, "run only")
            vals = pd.Series({x: frac(x, r.target) for x in comp.design}).dropna()
            if len(vals):
                rec.update({"comparator_designs": ", ".join(map(str, sorted(vals.index))),
                            "comparator_matched_on": matched,
                            "comparator_target_fraction_mean": float(vals.mean()),
                            "comparator_target_fraction_max": float(vals.max()),
                            "difference_vs_comparator_mean": float(r.achieved_target_fraction - vals.mean())})
        rows.append(rec)
    d = pd.concat([d.reset_index(drop=True), pd.DataFrame(rows)], axis=1)
    for n in names:
        d[f"in_training_{n}"] = d.design.isin(member[n])
    d["held_out_of_loop1_to_2_update"] = d.design.isin(HELD_OUT_UPDATE)
    d["R1.2v_holdout"] = d.design.isin(R12V_HOLDOUT)
    d = d.sort_values(["loop", "design"])

    gen = d[d.target != ""]
    per_loop = gen.groupby(["loop", "target"]).agg(
        n_designs=("design", "size"),
        designs=("design", lambda s: ", ".join(map(str, s))),
        achieved_min=("achieved_target_fraction", "min"),
        achieved_max=("achieved_target_fraction", "max"),
        n_above_comparator=("difference_vs_comparator_mean", lambda s: int((s > 0).sum()))).reset_index()
    all_loop = d.groupby("loop").agg(n_designs=("design", "size"),
                                     generated=("target", lambda s: int((s != "").sum()))).reset_index()

    readme = pd.DataFrame({"README": [
        "Every measured design, per loop, with its outcome and the data each model had.",
        "",
        "achieved_target_fraction: mean over usable wells of the target's classifier fraction (Mgk-Ery = five-label lineage).",
        "comparator: the base and control designs of the SAME run (247 in LPHO014; 276-280 in LPHO015),",
        "  matched on harvest day where possible. No success/failure verdict is given: target fractions are not",
        "  comparable across runs and harvest days, so each design is reported next to its own run's comparator.",
        "n_above_comparator counts designs whose achieved fraction exceeds their OWN comparator; it is a",
        "  description of the measured values, not a test. The per-target sheet gives no comparator value,",
        "  because designs of the same target can have different comparators (harvest-day matching); the",
        "  comparator of each design is on the All designs sheet.",
        "in_training_<loop>: the design's cells are in that loop's training file. The searches used an in-distribution",
        "  split (random 30% of training cells for validation), so the same designs were available to",
        "  configuration selection; no design outside the training file was used for selection.",
        "held_out_of_loop1_to_2_update: evaluated as out-of-sample designs for the Loop 1 -> 2 update (248-251).",
        "R1.2v_holdout: the nine screen designs held out of all R1.2.v trainings.",
        "predicted_target_fraction: empty; the model's prediction at generation time is not stored with the data.",
        "Caveat: the Loop 3 and Loop 4 generated designs have the same preceding training file (through design 259),",
        "  so the data files alone do not separate the two rounds; that distinction comes from the run records.",
    ]})
    path = out / "loop_accounting.xlsx"
    with pd.ExcelWriter(path) as xw:
        readme.to_excel(xw, sheet_name="README", index=False)
        all_loop.to_excel(xw, sheet_name="Designs per loop", index=False)
        per_loop.to_excel(xw, sheet_name="Generated per target", index=False)
        d.to_excel(xw, sheet_name="All designs", index=False)
    pd.set_option("display.width", 250)
    print(all_loop.to_string(index=False)); print()
    print(per_loop.round(3).to_string(index=False)); print()
    print(gen[["design", "loop", "run (experiment_id)", "target", "achieved_target_fraction",
               "comparator_designs", "comparator_matched_on", "comparator_target_fraction_mean",
               "difference_vs_comparator_mean", "previous_training_data"]].round(3).to_string(index=False))
    print(f"wrote {path}")


if __name__ == "__main__":
    main()
