"""Referee-facing summary of the held-out Loop 1 -> Loop 2 comparison: effect sizes, exact n, sampling units.

Referee comment: distinguish statistical tests across marker features or generated candidates from inference
across biological experiments; report effect sizes, uncertainty intervals, the exact n and the multiplicity
policy; a P value testing whether a correlation differs from zero is not evidence of improvement after
model updating.

This reshapes the existing held-out metrics (no new computation) into:
  Summary   one row per metric: how many of the held-out designs improved, the effect size across designs
            (median and range), and how much of the gap to the measurement noise floor was closed;
  PerDesign one row per design and metric: Loop 1 and Loop 2 values, the change, the seed agreement, the
            two nearest-training-design baselines and the noise floor;
  Units     what each number is counted over.

Sampling units, stated explicitly:
  design (n = 4)  the experimental unit for the improvement claim; held out from the Loop 1 -> Loop 2 update
  seed (n = 5)    repeated model training of the same configuration, nested within design; not a replicate
                  of the biology, so seed spread is reported but not used as the uncertainty of the claim
No P values are attached: with 4 designs the per-design direction of change and the effect size are reported
descriptively, which is also the multiplicity policy.
"""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

# direction of improvement; c2st_auc is best at 0.5 (indistinguishable), handled separately
LOWER_IS_BETTER = ["aitchison", "energy_distance", "hellinger", "jensen_shannon", "kl_pred_to_real",
                   "kl_real_to_pred", "marker_js", "marker_ks", "marker_w1", "mean_mae", "mean_rmse", "mmd",
                   "sd_mae", "sd_rmse", "symmetric_kl", "target_abs_error", "total_variation", "wasserstein_2"]
HIGHER_IS_BETTER = ["mean_ccc", "mean_pearson", "sd_ccc", "sd_pearson"]
DESCRIPTIVE = ["target_prop_pred", "target_prop_real"]
FAMILY = {**{m: "distribution" for m in ["aitchison", "energy_distance", "hellinger", "jensen_shannon",
                                         "kl_pred_to_real", "kl_real_to_pred", "mmd", "symmetric_kl",
                                         "total_variation", "wasserstein_2", "c2st_auc"]},
          **{m: "per-marker" for m in ["marker_js", "marker_ks", "marker_w1"]},
          **{m: "composition" for m in ["mean_ccc", "mean_mae", "mean_pearson", "mean_rmse", "sd_ccc",
                                        "sd_mae", "sd_pearson", "sd_rmse"]},
          "target_abs_error": "target"}
BASE1 = "Baseline: nearest Loop 1 training design"
BASE2 = "Baseline: nearest Loop 2 training design"
NOISE = "Noise floor (measured half vs half)"


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--metrics-dir", required=True)
    ap.add_argument("--out-dir", required=True)
    a = ap.parse_args()
    md = Path(a.metrics_dir)
    out = Path(a.out_dir)
    out.mkdir(parents=True, exist_ok=True)

    p = pd.read_csv(md / "paired_before_after.csv")
    info = json.load(open(md / "run_info.json"))
    targets = info["targets"]
    p = p[~p.metric.isin(DESCRIPTIVE)].copy()
    p["target_cell_type"] = p.design.astype(str).map(targets)
    p["family"] = p.metric.map(FAMILY).fillna("other")

    # signed improvement: positive = Loop 2 better than Loop 1
    def improvement(row):
        if row.metric == "c2st_auc":   # best at 0.5
            return abs(row.loop1_mean - 0.5) - abs(row.loop2_mean - 0.5)
        if row.metric in HIGHER_IS_BETTER:
            return row.loop2_mean - row.loop1_mean
        return row.loop1_mean - row.loop2_mean

    p["improvement"] = p.apply(improvement, axis=1)
    p["improved"] = p.improvement > 0

    # effect size 1: relative change from Loop 1
    denom = p.loop1_mean.abs().replace(0, np.nan)
    p["relative_change_vs_loop1"] = np.where(p.metric.isin(HIGHER_IS_BETTER + ["c2st_auc"]), np.nan,
                                             p.improvement / denom)
    # effect size 2: share of the Loop 1 -> noise floor gap that Loop 2 closes (bounded, interpretable)
    def gap_closed(row):
        nf = row[NOISE]
        if row.metric == "c2st_auc":
            l1, l2, nf = abs(row.loop1_mean - 0.5), abs(row.loop2_mean - 0.5), abs(nf - 0.5)
        elif row.metric in HIGHER_IS_BETTER:
            l1, l2 = -row.loop1_mean, -row.loop2_mean
            nf = -nf
        else:
            l1, l2 = row.loop1_mean, row.loop2_mean
        gap = l1 - nf
        return (l1 - l2) / gap if gap > 0 else np.nan

    p["gap_to_noise_floor_closed"] = p.apply(gap_closed, axis=1)
    p["beats_loop1_baseline"] = p.apply(
        lambda r: improvement(pd.Series({"metric": r.metric, "loop1_mean": r[BASE1], "loop2_mean": r.loop2_mean})) > 0,
        axis=1)

    per_design = p[["design", "target_cell_type", "family", "metric", "loop1_mean", "loop1_sd", "loop2_mean",
                    "loop2_sd", "improvement", "improved", "relative_change_vs_loop1",
                    "gap_to_noise_floor_closed", "seeds_improved", "n_seeds", BASE1, BASE2, NOISE,
                    "beats_loop1_baseline"]].sort_values(["family", "metric", "design"])
    per_design.to_csv(out / "per_design.csv", index=False)

    n_designs = p.design.nunique()
    g = p.groupby(["family", "metric"])
    summary = pd.DataFrame({
        "n_designs": g.design.nunique(),
        "designs_improved": g.improved.sum(),
        "all_seeds_agree_in_all_designs": g.apply(
            lambda d: bool((d.seeds_improved == d.n_seeds).all()) or bool((d.seeds_improved == 0).all()),
            include_groups=False),
        "median_relative_change": g.relative_change_vs_loop1.median(),
        "min_relative_change": g.relative_change_vs_loop1.min(),
        "max_relative_change": g.relative_change_vs_loop1.max(),
        "median_gap_to_noise_closed": g.gap_to_noise_floor_closed.median(),
        "min_gap_to_noise_closed": g.gap_to_noise_floor_closed.min(),
        "max_gap_to_noise_closed": g.gap_to_noise_floor_closed.max(),
        "designs_beating_loop1_baseline": g.beats_loop1_baseline.sum(),
    }).reset_index()
    summary["designs_improved"] = summary.designs_improved.astype(str) + f"/{n_designs}"
    summary["designs_beating_loop1_baseline"] = (summary.designs_beating_loop1_baseline.astype(str)
                                                 + f"/{n_designs}")
    summary = summary.sort_values(["family", "metric"])
    summary.to_csv(out / "summary_over_designs.csv", index=False)

    units = pd.DataFrame({
        "sampling unit": ["design", "seed", "cell", "marker"],
        "n": [n_designs, int(p.n_seeds.max()), info["args"]["num_samples"], len(info["classes"])],
        "what it is": [
            "held-out design (recipe); the experimental unit of the improvement claim, not used for the "
            "Loop 1 -> Loop 2 update",
            "repeated training of the same model configuration, nested within design; a computational "
            "replicate, not a biological one",
            "cells sampled per design for the distributional metrics",
            "cell-type classes over which the composition metrics are computed"],
        "used as the uncertainty of the improvement claim": ["yes", "no", "no", "no"]})

    readme = pd.DataFrame({"README": [
        "Held-out comparison of the Loop 1 and Loop 2 forward models, reshaped from the existing metric runs.",
        "",
        f"Designs (n = {n_designs}): " + ", ".join(f"{d} ({targets[str(d)]})" for d in sorted(p.design.unique())),
        "Each was held out of the Loop 1 -> Loop 2 model update, so the comparison is out of sample.",
        "",
        "Effect sizes:",
        "  relative change vs Loop 1 = improvement / Loop 1 value (for metrics where lower is better)",
        "  gap to noise floor closed = share of the Loop 1 -> noise-floor distance removed by Loop 2;",
        "    1.0 means Loop 2 reaches the floor set by re-measuring the same culture, 0 means no change",
        "",
        "Comparators per design: the nearest training design in Loop 1 and in Loop 2 (what could be achieved",
        "by copying the closest recipe already measured), and the measurement noise floor.",
        "",
        "Sampling units: see the Units sheet. The improvement claim is made across designs (n = 4). Seed",
        "spread is reported per design but is variation of repeated model training, not of the biology.",
        "",
        "Multiplicity policy: no P values are attached. With 4 designs, effect sizes and the per-design",
        "direction of change are reported descriptively across all metrics; no metric is selected post hoc",
        "and none is tested for significance.",
    ]})

    path = out / "R1.2_improvement_reporting.xlsx"
    with pd.ExcelWriter(path) as xw:
        readme.to_excel(xw, sheet_name="README", index=False)
        summary.to_excel(xw, sheet_name="Summary", index=False)
        per_design.to_excel(xw, sheet_name="PerDesign", index=False)
        units.to_excel(xw, sheet_name="Units", index=False)

    pd.set_option("display.width", 250)
    print(summary[["family", "metric", "designs_improved", "median_relative_change",
                   "median_gap_to_noise_closed", "designs_beating_loop1_baseline"]].round(3).to_string(index=False))
    print(f"\nwrote {path}")


if __name__ == "__main__":
    main()
