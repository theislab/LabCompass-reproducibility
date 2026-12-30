"""
Update the R1.1 design crosswalk for referee comment 1.1.ii.

  1. verify every sheet against the cell-level metadata and report any mismatch
  2. add the outcome of each individual culture (per-well cell-type composition)
  3. flag, per design, whether a contemporaneous donor-matched control was cultured
     alongside it (same run, same cell source)

Writes R1.1_design_crosswalk.xlsx next to the draft; the draft is left untouched.
"""
from pathlib import Path
import numpy as np, pandas as pd

REPO = Path(__file__).resolve().parents[2]
BASE = REPO / "project_folder/revisions/R1.1_donors"
DRAFT = BASE / "R1.1_design_crosswalk_DRAFT.xlsx"
COMP = BASE / "panel_candidates/all_wells/wells_composition_all.csv"
OUT = BASE / "R1.1_design_crosswalk.xlsx"

CONTROL_CATS = ("control", "expert", "reference", "historical", "base design")


def check(label, ok, detail=""):
    print(f"[{'OK ' if ok else 'FAIL'}] {label}{(' — ' + detail) if detail else ''}", flush=True)
    return ok


def main():
    xl = pd.ExcelFile(DRAFT)
    readme = xl.parse("README")
    runs, designs, wells = (xl.parse(s) for s in ("Runs", "Designs", "Wells"))
    comp = pd.read_csv(COMP)
    print(f"draft: runs={len(runs)} designs={len(designs)} wells={len(wells)}; comp rows={len(comp)}\n")

    # ------------------------------------------------------------ 1. verify
    allok = True
    allok &= check("wells sheet row count matches metadata", len(wells) == len(comp),
                   f"{len(wells)} vs {len(comp)}")
    allok &= check("design count", designs.design.nunique() == comp.experiment_number.nunique(),
                   f"{designs.design.nunique()} vs {comp.experiment_number.nunique()}")
    allok &= check("n wells per design sums to total",
                   int(designs["n wells"].sum()) == len(wells), f"{int(designs['n wells'].sum())}")
    # per-design well counts
    a = designs.set_index("design")["n wells"].sort_index()
    b = comp.groupby("experiment_number").size().sort_index()
    bad = a.index[a.reindex(b.index).fillna(-1).values != b.values]
    allok &= check("per-design well counts agree", len(bad) == 0, f"{len(bad)} mismatched: {list(bad)[:6]}")
    # one run and one source per design
    rs = comp.groupby("experiment_number").agg(nr=("experiment_id", "nunique"),
                                               ns=("source_id", "nunique"))
    allok &= check("each design sits in exactly one run", (rs.nr == 1).all())
    allok &= check("each design sits on exactly one source", (rs.ns == 1).all())
    allok &= check("each run uses exactly one source",
                   (comp.groupby("experiment_id").source_id.nunique() == 1).all())
    # source / run agreement between sheet and metadata
    m = comp.groupby("experiment_number").agg(src=("source_id", "first"), run=("experiment_id", "first"))
    d2 = designs.set_index("design")
    allok &= check("design -> source agrees with metadata",
                   d2["cell source (source_id)"].reindex(m.index).eq(m.src).all())
    allok &= check("design -> run agrees with metadata",
                   d2["run (experiment_id)"].reindex(m.index).eq(m.run).all())
    # harvest day consistent within a design
    hd = comp.groupby("experiment_number")["days_of_culture_harvest"].nunique()
    allok &= check("harvest day unique per design", (hd == 1).all(),
                   f"{int((hd > 1).sum())} designs with several harvest days")
    # selection category populated
    sc = designs["selection category"]
    allok &= check("selection category populated", sc.notna().all(),
                   f"{int(sc.isna().sum())} blank")
    print(f"\nselection categories: {dict(sc.value_counts())}\n")

    # ---------------------------------------- 2. per-well outcome composition
    pcols = [c for c in comp.columns if c.startswith("prop_")]
    keep = ["well", "experiment_number", "well_id", "plate", "n_cells_total",
            "n_cells_labelled"] + pcols
    wo = comp[keep].rename(columns={"experiment_number": "design"})
    wo = wo.rename(columns={c: "outcome_" + c[len("prop_"):] for c in pcols})
    wo["outcome_dominant_population"] = comp[pcols].idxmax(1).str[len("prop_"):].values
    wo["outcome_dominant_fraction"] = comp[pcols].max(1).values
    merged = wells.merge(wo.drop(columns=["plate"]), on=["design", "well_id"], how="left",
                         validate="one_to_one")
    check("every well got a composition", merged["outcome_dominant_population"].notna().all(),
          f"{int(merged['outcome_dominant_population'].isna().sum())} missing")

    # --------------------------------- 3. contemporaneous donor-matched control
    cat = designs["selection category"].astype(str).str.lower()
    designs["is_control"] = cat.str.contains("|".join(CONTROL_CATS), na=False)
    key = list(zip(designs["run (experiment_id)"], designs["cell source (source_id)"]))
    by_run = {k: sorted(v) for k, v in designs[designs.is_control]
              .groupby(["run (experiment_id)", "cell source (source_id)"])["design"]
              .apply(list).items()}
    lists, flags = [], []
    for dsg, k, isc in zip(designs["design"], key, designs["is_control"]):
        others = [x for x in by_run.get(k, []) if x != dsg]          # a control is not its own control
        lists.append(", ".join(map(str, others)))
        if others:
            flags.append("yes (this design is itself a control)" if isc else "yes")
        else:
            flags.append("is the only control in its run" if isc else "no")
    designs["contemporaneous donor-matched controls (same run, same source)"] = lists
    designs["has contemporaneous donor-matched control"] = flags
    print(f"\ncontrols found: {int(designs.is_control.sum())} designs")
    print(designs["has contemporaneous donor-matched control"].value_counts().to_string())

    # replication type, stated explicitly
    designs["replication within run (wells)"] = "technical: replicate culture wells"
    designs["replication across runs"] = np.where(
        designs["n distinct runs with this design"].fillna(1) > 1,
        "biological: same composition cultured in another run / source",
        "none: measured in a single run")

    # ---------------------------------------------------------------- write
    extra = pd.DataFrame({"README": [
        "", "ADDITIONS (referee comment 1.1.ii)",
        "  Wells sheet: outcome_* columns give the cell-type composition of each individual culture well",
        "    (proportions of 24 classifier labels), plus the dominant population and its fraction.",
        "  Designs sheet: contemporaneous donor-matched controls = control designs cultured in the same run",
        "    on the same cell source; replication columns state technical (wells) vs biological (across runs).",
        "    A design counts as a control if its selection category names it a control, a reference, an expert /",
        "    historical protocol, or the base design of that round; a control is never listed as its own control.",
        "  Donor identifiers and pool composition remain to be supplied by the wet-lab team.",
        "  Variance decomposition across wells, runs and cell sources is reported separately",
        "    (reproducibility/full and figures_paper).",
    ]})
    with pd.ExcelWriter(OUT, engine="openpyxl") as w:
        pd.concat([readme, extra], ignore_index=True).to_excel(w, "README", index=False)
        runs.to_excel(w, "Runs", index=False)
        designs.drop(columns=["is_control"]).to_excel(w, "Designs", index=False)
        merged.to_excel(w, "Wells", index=False)
    print(f"\nwrote {OUT}")
    print("ALL CHECKS PASSED" if allok else "\n*** SOME CHECKS FAILED — see above ***")


if __name__ == "__main__":
    main()
