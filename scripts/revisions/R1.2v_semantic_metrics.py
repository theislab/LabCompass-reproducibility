"""R1.2.v - read-outs at the level of cell types, from an evaluation run of R1.2v_evaluate_holdout.py.

Reads composition_long.csv and ct_metrics_long.csv (written by the evaluation) and compares a model arm with
its nearest-neighbour baseline arm (default C vs NN-C), stage by stage.

1. Target-fraction error, for the designs that were generated for a target (targets from the crosswalk).
   Target fraction = classifier fraction of the target's labels (TARGET_LABELS, as in R2_loop_accounting.py).
   error = predicted - measured (signed) and |predicted - measured|; model values are averaged over seeds first.
2. Per-cell-type distances (energy distance, mean marker W1 on z-scored markers). For each design and stage only
   the cell types that qualify for both the model (in every seed) and the baseline are used, so the two are
   compared on the same types; the design's score is the unweighted mean over those types. Coverage = number
   of types used and the measured-cell fraction they cover.

Outputs (in --eval-dir/semantic): target_fraction_per_design.csv, target_fraction_table.csv,
ct_per_design.csv, ct_table.csv, and per_design_semantic.csv (same columns as per_design.csv, for the
plot script's --extra option).
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from R2_loop_accounting import TARGET_LABELS, target_of  # noqa: E402

STAGES = ["D1", "D2", "D2p5", "D3", "D4", "D4b"]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--eval-dir", required=True)
    ap.add_argument("--crosswalk", required=True)
    ap.add_argument("--model-arm", default="C")
    ap.add_argument("--nn-arm", default="NN-C")
    ap.add_argument("--nn-dir", default=None, help="evaluation directory holding the baseline rows "
                    "(default: --eval-dir)")
    ap.add_argument("--out-subdir", default="semantic", help="output folder inside --eval-dir")
    a = ap.parse_args()
    ev = Path(a.eval_dir)
    out = ev / a.out_subdir
    out.mkdir(exist_ok=True)
    arms = [a.model_arm, a.nn_arm]

    cw = pd.read_excel(a.crosswalk, sheet_name="Designs")
    targets = {int(d): target_of(c) for d, c in zip(cw.design, cw["selection category"])}

    nd = Path(a.nn_dir) if a.nn_dir else ev
    def load(name):
        x = pd.read_csv(ev / name)
        y = pd.read_csv(nd / name)
        return pd.concat([x[x.arm == a.model_arm], y[y.arm == a.nn_arm]], ignore_index=True)
    comp = load("composition_long.csv")
    if not {a.model_arm, a.nn_arm} <= set(comp.arm):
        raise SystemExit(f"missing arms: found {sorted(set(comp.arm))}")
    classes = set(comp.cell_type)
    missing = {l for labs in TARGET_LABELS.values() for l in labs} - classes
    if missing:
        raise SystemExit(f"target labels not among the classifier classes: {sorted(missing)}")

    # 1. target-fraction error
    comp["target"] = comp.design.map(targets).fillna("")
    tc = comp[comp.target != ""].copy()
    tc = tc[[ct in TARGET_LABELS[t] for ct, t in zip(tc.cell_type, tc.target)]]
    tfs = tc.groupby(["design", "target", "arm", "stage", "seed"])[["frac_pred", "frac_real"]].sum().reset_index()
    tfs["signed_error"] = tfs.frac_pred - tfs.frac_real
    tfs["abs_error"] = tfs.signed_error.abs()
    tf = tfs.groupby(["design", "target", "arm", "stage"]).mean(numeric_only=True).reset_index().drop(columns="seed")
    tf_sd = tfs.groupby(["design", "arm", "stage"]).abs_error.std()
    tf.to_csv(out / "target_fraction_per_design.csv", index=False)

    w = tf.pivot_table(index=["design", "stage"], columns="arm", values="abs_error").dropna().reset_index()
    rows = []
    for st in STAGES:
        for arm in arms:
            s = tf[(tf.arm == arm) & (tf.stage == st)]
            if s.empty:
                continue
            ws = w[w.stage == st]
            rows.append({"stage": st, "arm": arm, "n_designs": len(s),
                         "median_abs_error": s.abs_error.median(), "mean_abs_error": s.abs_error.mean(),
                         "mean_signed_error": s.signed_error.mean(),
                         "n_designs_model_better": int((ws[a.model_arm] < ws[a.nn_arm]).sum())
                         if arm == a.model_arm and len(ws) else np.nan})
    pd.DataFrame(rows).to_csv(out / "target_fraction_table.csv", index=False)

    # 2. per-cell-type distances on the types that qualify for both arms
    ct = load("ct_metrics_long.csv")
    nseed = ct[ct.arm == a.model_arm].groupby(["design", "stage"]).seed.nunique()
    frac_real = comp.groupby(["design", "cell_type"]).frac_real.first()
    per_design = []
    for (d, st), g in ct.groupby(["design", "stage"]):
        m, n = g[g.arm == a.model_arm], g[g.arm == a.nn_arm]
        if m.empty or n.empty:
            continue
        ok_m = m.groupby("cell_type").seed.nunique()
        ok_m = set(ok_m[ok_m == nseed[(d, st)]].index)
        common = sorted(ok_m & set(n.cell_type))
        if not common:
            continue
        for arm, gg in ((a.model_arm, m), (a.nn_arm, n)):
            v = gg[gg.cell_type.isin(common)].groupby("cell_type")[["energy_distance", "marker_w1"]].mean()
            per_design.append({"design": d, "stage": st, "arm": arm, "n_types": len(common),
                               "real_fraction_covered": float(sum(frac_real[(d, c)] for c in common)),
                               "types": ";".join(common),
                               "ct_energy_distance": v.energy_distance.mean(), "ct_marker_w1": v.marker_w1.mean()})
    pdd = pd.DataFrame(per_design)
    pdd.to_csv(out / "ct_per_design.csv", index=False)
    rows = []
    for st in STAGES:
        s = pdd[pdd.stage == st]
        if s.empty:
            continue
        for met in ["ct_energy_distance", "ct_marker_w1"]:
            wv = s.pivot_table(index="design", columns="arm", values=met)
            rows.append({"stage": st, "metric": met, "n_designs": len(wv),
                         f"median_{a.model_arm}": wv[a.model_arm].median(),
                         f"median_{a.nn_arm}": wv[a.nn_arm].median(),
                         "n_designs_model_better": int((wv[a.model_arm] < wv[a.nn_arm]).sum()),
                         "median_n_types": s[s.arm == a.model_arm].n_types.median(),
                         "median_real_fraction_covered": s[s.arm == a.model_arm].real_fraction_covered.median()})
    pd.DataFrame(rows).to_csv(out / "ct_table.csv", index=False)

    # long per-design table in the format of per_design.csv
    band = pd.read_csv(ev / "per_design.csv").drop_duplicates("design").set_index("design")["band"]
    long = []
    for r in tf.itertuples():
        for met, v in (("target_fraction_abs_error", r.abs_error), ("target_fraction_signed_error", r.signed_error)):
            long.append({"arm": r.arm, "stage": r.stage, "design": r.design, "metric": met, "value_mean": v,
                         "seed_sd": tf_sd.get((r.design, r.arm, r.stage), np.nan)})
    for r in pdd.itertuples():
        for met in ("ct_energy_distance", "ct_marker_w1"):
            long.append({"arm": r.arm, "stage": r.stage, "design": r.design, "metric": met,
                         "value_mean": getattr(r, met), "seed_sd": np.nan})
    long = pd.DataFrame(long)
    long["band"] = long.design.map(band)
    long["n_seeds"] = np.where(long.arm == a.model_arm, nseed.max(), 1)
    long[["arm", "stage", "design", "band", "metric", "value_mean", "seed_sd", "n_seeds"]].to_csv(
        out / "per_design_semantic.csv", index=False)
    print(pd.DataFrame(rows).to_string(index=False))
    print(pd.read_csv(out / "target_fraction_table.csv").to_string(index=False))


if __name__ == "__main__":
    main()
