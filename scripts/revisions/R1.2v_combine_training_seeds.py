"""R1.2.v final experiment - average the models trained with different seeds into one arm.

Reads, from --eval-dir, per_design.csv and the per-arm semantic folders (semantic_<arm>/per_design_semantic.csv,
written by R1.2v_semantic_metrics.py --out-subdir semantic_<arm>). For each design, stage and metric the
combined arm (--out-arm) is the mean over the training seeds of the per-model values (each already a mean over
generation seeds); seed_sd is the SD across training seeds. Baseline rows (--nn-arm) are kept; for the
per-cell-type metrics they are averaged over the per-arm files (they differ only through the cell types shared
with each model).

Writes to --eval-dir/<out-subdir>: per_design.csv, semantic/per_design_semantic.csv, noise_floor.csv (copied),
so the plot scripts can be pointed at it, plus the stage-wise baseline comparison:
nn_comparison_per_design.csv and nn_comparison_summary.csv (test designs; controls listed separately).
"""
import argparse
import shutil
from pathlib import Path

import pandas as pd

COLS = ["arm", "stage", "design", "band", "metric", "value_mean", "seed_sd", "n_seeds"]
TABLE_METRICS = ["aitchison", "jensen_shannon", "target_fraction_abs_error", "ct_energy_distance", "ct_marker_w1"]


def combine(df, arms, out_arm, nn_arm):
    m = df[df.arm.isin(arms)]
    n_runs = m.groupby(["stage", "design", "metric"]).arm.nunique()
    if (n_runs != len(arms)).any():
        bad = n_runs[n_runs != len(arms)]
        print(f"note: {len(bad)} design/stage/metric cells lack some training seeds, e.g. {bad.index[0]}")
    g = m.groupby(["stage", "design", "band", "metric"]).value_mean
    f = pd.concat([g.mean().rename("value_mean"), g.std().rename("seed_sd"), g.count().rename("n_seeds")],
                  axis=1).reset_index().assign(arm=out_arm)
    nn = (df[df.arm == nn_arm].groupby(["stage", "design", "band", "metric"]).value_mean.mean()
          .reset_index().assign(arm=nn_arm, seed_sd=float("nan"), n_seeds=1))
    return pd.concat([f, nn], ignore_index=True)[COLS]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--eval-dir", required=True)
    ap.add_argument("--arms", default="F42,F43,F44")
    ap.add_argument("--out-arm", default="F")
    ap.add_argument("--nn-arm", default="NN-C")
    ap.add_argument("--out-subdir", default="combined")
    ap.add_argument("--test-designs", default="261,262,263,264,265,266,267,268,269")
    ap.add_argument("--control-designs", default="276,278")
    a = ap.parse_args()
    ev = Path(a.eval_dir)
    arms = a.arms.split(",")
    out = ev / a.out_subdir
    (out / "semantic").mkdir(parents=True, exist_ok=True)
    (out / "figures").mkdir(exist_ok=True)

    per = combine(pd.read_csv(ev / "per_design.csv"), arms, a.out_arm, a.nn_arm)
    per.to_csv(out / "per_design.csv", index=False)
    sem = pd.concat([pd.read_csv(ev / f"semantic_{x}" / "per_design_semantic.csv") for x in arms],
                    ignore_index=True)
    sem = combine(sem, arms, a.out_arm, a.nn_arm)
    sem.to_csv(out / "semantic" / "per_design_semantic.csv", index=False)
    shutil.copy(ev / "noise_floor.csv", out / "noise_floor.csv")

    allm = pd.concat([per, sem], ignore_index=True)
    allm = allm[allm.metric.isin(TABLE_METRICS)]
    w = allm.pivot_table(index=["stage", "design", "metric"], columns="arm", values="value_mean").reset_index()
    sd = allm[allm.arm == a.out_arm].set_index(["stage", "design", "metric"]).seed_sd
    w["model_sd_training_seeds"] = sd.reindex(pd.MultiIndex.from_frame(w[["stage", "design", "metric"]])).values
    test = [int(x) for x in a.test_designs.split(",")]
    ctrl = [int(x) for x in a.control_designs.split(",")]
    w["set"] = w.design.map(lambda d: "test" if d in test else ("control" if d in ctrl else "other"))
    w = w.rename(columns={a.out_arm: "model", a.nn_arm: "nearest_neighbour"})
    w["model_better"] = w.model < w.nearest_neighbour
    w.to_csv(out / "nn_comparison_per_design.csv", index=False)

    rows = []
    for (st, met, s), g in w[w.set != "other"].groupby(["stage", "metric", "set"]):
        g = g.dropna(subset=["model", "nearest_neighbour"])
        rows.append({"stage": st, "metric": met, "set": s, "n_designs": len(g),
                     "median_model": g.model.median(), "median_nearest_neighbour": g.nearest_neighbour.median(),
                     "n_designs_model_better": int(g.model_better.sum())})
    summ = pd.DataFrame(rows)
    summ.to_csv(out / "nn_comparison_summary.csv", index=False)
    with pd.option_context("display.width", 200):
        print(summ[summ.set == "test"].to_string(index=False))
    print("wrote", out)


if __name__ == "__main__":
    main()
