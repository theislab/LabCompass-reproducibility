"""R1.2.v final experiment - the two presentation items.

1. Performance curves for all metrics: for each training seed, the mean over the test designs at each stage;
   the curve is the mean over training seeds, error bars = standard error over training seeds.
2. Table at D3, model vs nearest-neighbour baseline, cell-type-level metrics only: mean over test designs
   (model: mean +- standard error over training seeds), median over test designs, number of designs where the model
   (mean over training seeds) is better.

Reads --eval-dir/per_design.csv and --eval-dir/semantic_<arm>/per_design_semantic.csv.
Writes --eval-dir/<out-subdir>/figures/performance_all_metrics.png and d3_vs_nn_table.{csv,md}.
"""
import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

STAGES = ["D1", "D2", "D3"]
SEMANTIC = {"aitchison": "Aitchison distance", "jensen_shannon": "Jensen-Shannon divergence",
            "total_variation": "total variation", "target_fraction_abs_error": "target-fraction error",
            "ct_energy_distance": "per-cell-type energy distance", "ct_marker_w1": "per-cell-type marker W1"}
HIGHER_BETTER = {"mean_pearson", "mean_ccc", "sd_pearson", "sd_ccc"}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--eval-dir", required=True)
    ap.add_argument("--arms", default="F42,F43,F44")
    ap.add_argument("--nn-arm", default="NN-C")
    ap.add_argument("--designs", default="261,262,263,264,265,266,267,268,269")
    ap.add_argument("--out-subdir", default="combined")
    a = ap.parse_args()
    ev = Path(a.eval_dir)
    arms = a.arms.split(",")
    designs = [int(x) for x in a.designs.split(",")]
    out = ev / a.out_subdir
    (out / "figures").mkdir(parents=True, exist_ok=True)

    per = pd.read_csv(ev / "per_design.csv")
    sem = pd.concat([pd.read_csv(ev / f"semantic_{x}" / "per_design_semantic.csv").assign(_src=x) for x in arms],
                    ignore_index=True)
    sem_model = sem[sem.arm.isin(arms)]
    sem_nn = sem[sem.arm == a.nn_arm].groupby(["stage", "design", "metric"], as_index=False).value_mean.mean() \
        .assign(arm=a.nn_arm)
    df = pd.concat([per, sem_model, sem_nn], ignore_index=True)
    df = df[df.design.isin(designs) & df.stage.isin(STAGES)]
    df = df[df.metric != "target_fraction_signed_error"]

    # 1. curves
    m = df[df.arm.isin(arms)]
    n_des = m.groupby(["metric", "arm", "stage"]).design.nunique()
    if (n_des != len(designs)).any():
        print("note: some metric/arm/stage cells miss designs:", n_des[n_des != len(designs)].to_dict())
    seed_means = m.groupby(["metric", "arm", "stage"]).value_mean.mean().reset_index()
    curve = seed_means.groupby(["metric", "stage"]).value_mean.agg(["mean", "sem"]).reset_index()
    first = [x for x in SEMANTIC if x in set(curve.metric)]
    rest = sorted(x for x in set(curve.metric) if x not in SEMANTIC)
    mets = first + rest
    nc = 6
    nr = -(-len(mets) // nc)
    fig, axes = plt.subplots(nr, nc, figsize=(2.9 * nc, 2.4 * nr), squeeze=False)
    for ax, met in zip(axes.flat, mets):
        c = curve[curve.metric == met].set_index("stage").reindex(STAGES)
        ax.errorbar(range(3), c["mean"], yerr=c["sem"], fmt="o-", color="#0a9396", capsize=3, linewidth=1.8)
        ax.set_xticks(range(3))
        ax.set_xticklabels(STAGES, fontsize=8)
        ax.tick_params(axis="y", labelsize=7)
        ax.set_title(SEMANTIC.get(met, met.replace("_", " ")) + (" (higher = better)" if met in HIGHER_BETTER
                                                                   else ""), fontsize=8)
    for j in range(len(mets), axes.size):
        axes.flat[j].axis("off")
    fig.suptitle(f"Mean over the {len(designs)} test designs by training stage "
                 f"(error bars = standard error over {len(arms)} training seeds)", fontsize=11)
    fig.tight_layout()
    fig.savefig(out / "figures" / "performance_all_metrics.png", dpi=180)
    plt.close(fig)
    curve.to_csv(out / "performance_all_metrics.csv", index=False)

    # 2. D3 table
    rows = []
    d3 = df[df.stage == "D3"]
    for met, lab in SEMANTIC.items():
        s = d3[d3.metric == met]
        if s.empty:
            continue
        mod_seed = s[s.arm.isin(arms)].groupby("arm").value_mean.mean()
        mod_des = s[s.arm.isin(arms)].groupby("design").value_mean.mean()
        nn_des = s[s.arm == a.nn_arm].set_index("design").value_mean
        both = pd.concat([mod_des.rename("m"), nn_des.rename("n")], axis=1).dropna()
        rows.append({"metric": lab, "n_designs": len(both),
                     "model_mean": mod_seed.mean(), "model_se_training_seeds": mod_seed.sem(),
                     "nn_mean": nn_des.loc[both.index].mean(),
                     "model_median": mod_des.loc[both.index].median(), "nn_median": both.n.median(),
                     "n_designs_model_better": int((both.m < both.n).sum())})
    t = pd.DataFrame(rows)
    t.to_csv(out / "d3_vs_nn_table.csv", index=False)
    md = ["| metric | model (mean ± SE over seeds) | nearest neighbour (mean) | model median | NN median "
          "| designs model better |", "|---|---|---|---|---|---|"]
    for r in t.itertuples():
        md.append(f"| {r.metric} | {r.model_mean:.3g} ± {r.model_se_training_seeds:.2g} | {r.nn_mean:.3g} "
                  f"| {r.model_median:.3g} | {r.nn_median:.3g} | {r.n_designs_model_better}/{r.n_designs} |")
    (out / "d3_vs_nn_table.md").write_text("\n".join(md) + "\n")
    print("\n".join(md))
    print("wrote", out)


if __name__ == "__main__":
    main()
