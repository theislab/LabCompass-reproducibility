"""Draw the R1.2.v hold-out figure from the tables written by R1.2v_evaluate_holdout.py.

The evaluation writes its tables before the figure, so the figure can be (re)drawn without repeating the
generation step: after a run that failed late, or to change the metrics shown. Reads per_design.csv and
noise_floor.csv from the evaluation directory; writes only the figure.
"""

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

STAGES = ["D1", "D2", "D2p5", "D3", "D4", "D4b"]
ARM_COLOUR = {"A": "#780000", "B": "#669bbc", "C": "#0a9396",
              "NN-AB": "#adb5bd", "NN-C": "#6c757d", "F": "#0a9396"}
ARM_LABEL = {"A": "arm A (re-selected)", "B": "arm B (frozen, 9 designs held out)",
             "C": "arm C (frozen, full training data)",
             "NN-AB": "nearest training design (arm A/B pools)",
             "NN-C": "nearest training design (arm C pools)",
             "F": "model (mean of 3 training seeds)"}
BAND_COLOUR = {"near": "#0a9396", "medium": "#ee9b00", "far": "#ae2012"}
BAND_ORDER = ["near", "medium", "far"]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--eval-dir", required=True, nargs="+",
                    help="one or more evaluation directories; their tables are concatenated")
    ap.add_argument("--shared-d1-arm", default="A",
                    help="the arm whose D1 model is shared; it is drawn as the start of both arms")
    ap.add_argument("--scale", choices=["log", "linear"], default="log",
                    help="y scale for the distance metrics; c2st_auc is always linear")
    ap.add_argument("--metrics", default="energy_distance,mmd,marker_w1,jensen_shannon,mean_mae,total_variation",
                    help='comma-separated, or "all" for every metric present except the C2ST AUC and the '
                         'per-marker SD metrics (sd_*), which track spread rather than location')
    ap.add_argument("--extra", nargs="*", default=[],
                    help="further tables in the per_design.csv format (e.g. semantic/per_design_semantic.csv)")
    ap.add_argument("--designs", default=None, help="comma-separated designs to include (default: all)")
    ap.add_argument("--stages", default=None, help="comma-separated stages to draw (default: all present)")
    ap.add_argument("--ncols", type=int, default=0, help="panels per row (0: chosen from the count)")
    ap.add_argument("--no-noise-floor", action="store_true",
                    help="omit the noise-floor line; it compresses the y range when the error is far above it")
    ap.add_argument("--name", default="holdout_stage_trend")
    ap.add_argument("--group", choices=["arm", "band"], default="arm",
                    help="one bold line per arm (default), or per design-space distance band")
    ap.add_argument("--arm", default="B",
                    help="with --group band, the arm to show (bands cannot be pooled across arms)")
    ap.add_argument("--arms", default=None,
                    help="comma-separated arms to draw (default: all present). Use when the arms share a "
                         "model at some stages and drawing both would show the same curve twice.")
    ap.add_argument("--centre", choices=["median", "mean"], default="median",
                    help="the bold line; with 3 designs per band the mean is the more usual summary")
    ap.add_argument("--relative-to", default=None,
                    help="plot each design's %% change from this stage (e.g. D1) instead of the raw value; "
                         "removes the between-design spread in difficulty")
    ap.add_argument("--n-boot", type=int, default=2000, help="bootstrap resamples for --spread ci")
    ap.add_argument("--spread", choices=["band", "lines", "none", "ci"], default="band",
                    help="band: shaded inter-quartile ribbon (default); lines: one faint line per design")
    ap.add_argument("--outer-band", action="store_true",
                    help="also shade the 10th-90th percentile, lighter, outside the inter-quartile band")
    a = ap.parse_args()
    dirs = [Path(x) for x in a.eval_dir]
    d = dirs[0]
    per = pd.concat([pd.read_csv(x / "per_design.csv") for x in dirs] + [pd.read_csv(x) for x in a.extra],
                    ignore_index=True)
    nf = (pd.concat([pd.read_csv(x / "noise_floor.csv") for x in dirs], ignore_index=True)
          .groupby("metric")["noise_floor"].median())
    # the D1 model is shared by both arms: show it as the start of each arm's line
    d1 = per[(per.stage == "D1") & (per.arm == a.shared_d1_arm)]
    for other in sorted(set(per.arm) - {a.shared_d1_arm}):
        if not d1.empty and not ((per.arm == other) & (per.stage == "D1")).any():
            per = pd.concat([per, d1.assign(arm=other)], ignore_index=True)
    if a.designs:
        per = per[per.design.isin([int(x) for x in a.designs.split(",")])]
    if a.stages:
        per = per[per.stage.isin([x.strip() for x in a.stages.split(",")])]
    if a.arms:
        keep = [x.strip() for x in a.arms.split(",")]
        per = per[per.arm.isin(keep)]
        if per.empty:
            raise SystemExit(f"no rows for arms {keep}")
    if a.relative_to:
        base = (per[per.stage == a.relative_to].set_index(["arm", "design", "metric"])["value_mean"])
        idx = pd.MultiIndex.from_frame(per[["arm", "design", "metric"]])
        b = base.reindex(idx).values
        v = per["value_mean"].values
        pts = (per["metric"] == "target_fraction_abs_error").values   # near-zero baselines: use % points
        per = per.assign(value_mean=np.where(pts, 100 * (v - b), 100 * (v / b - 1)))[~np.isnan(b)]
    if a.group == "band":
        per = per[per.arm == a.arm]
        if per.empty:
            raise SystemExit(f"no rows for arm {a.arm}")
        per = per.assign(_grp=per["band"])
        colours, labels = BAND_COLOUR, {b: f"{b} (n={n})" for b, n in
                                        per.drop_duplicates("design")["band"].value_counts().items()}
        keys = [b for b in BAND_ORDER if b in set(per._grp)]
    else:
        per = per.assign(_grp=per["arm"])
        colours, labels = ARM_COLOUR, ARM_LABEL
        keys = sorted(per._grp.unique())
    if a.metrics.strip().lower() == "all":
        show = sorted(m for m in set(per.metric) if m != "c2st_auc" and not m.startswith("sd_"))
    else:
        show = [m.strip() for m in a.metrics.split(",")]
    order = [s for s in STAGES if s in set(per.stage)]
    (d / "figures").mkdir(parents=True, exist_ok=True)

    ncols = a.ncols if a.ncols > 0 else (3 if len(show) <= 6 else min(5, -(-len(show) ** 0.5 // 1).__int__()))
    nrows = -(-len(show) // ncols)
    fig, axes = plt.subplots(nrows, ncols, figsize=(4.7 * ncols, 3.9 * nrows), squeeze=False)
    for ax, met in zip(axes.flat, show):
        sub_all = per[per.metric == met]
        for gk in keys:
            sub = sub_all[sub_all._grp == gk]
            col = colours.get(gk, "0.3")
            x = range(len(order))
            if a.spread == "lines":
                for _, sd in sub.groupby("design"):
                    ax.plot(x, sd.set_index("stage")["value_mean"].reindex(order).values,
                            color=col, alpha=0.3, linewidth=0.8)
            elif a.spread == "ci":   # bootstrap 95% CI of the centre over designs
                brng = np.random.default_rng(0)
                lo, hi = [], []
                for st in order:
                    v = sub.loc[sub.stage == st, "value_mean"].dropna().values
                    if len(v) == 0:
                        lo.append(np.nan); hi.append(np.nan); continue
                    bs = getattr(np, a.centre)(v[brng.integers(0, len(v), (a.n_boot, len(v)))], axis=1)
                    lo.append(np.percentile(bs, 2.5)); hi.append(np.percentile(bs, 97.5))
                ax.fill_between(x, lo, hi, color=col, alpha=0.22, linewidth=0)
            elif a.spread == "band":
                g = sub.groupby("stage")["value_mean"]
                if a.outer_band:
                    ax.fill_between(x, g.quantile(0.10).reindex(order).values,
                                    g.quantile(0.90).reindex(order).values,
                                    color=col, alpha=0.10, linewidth=0)
                ax.fill_between(x, g.quantile(0.25).reindex(order).values,
                                g.quantile(0.75).reindex(order).values,
                                color=col, alpha=0.22, linewidth=0)
            med = sub.groupby("stage")["value_mean"].agg(a.centre).reindex(order)
            ax.plot(x, med.values, "o-", color=col, linewidth=2,
                    label=labels.get(gk, gk))
        if met in nf.index and not a.no_noise_floor:
            ax.axhline(nf[met], color="0.4", linestyle="--", linewidth=1, label="noise floor")
        # a log axis silently drops non-positive values, which the correlation metrics (CCC, Pearson)
        # and the C2ST AUC can take; those panels are drawn linear.
        if a.relative_to:
            ax.axhline(0, color="0.5", linewidth=0.8)
            ax.set_ylabel(f"{'change in % points' if met == 'target_fraction_abs_error' else '% change'} "
                          f"from {a.relative_to}")
        elif a.scale == "log" and met != "c2st_auc" and (sub_all.value_mean > 0).all():
            ax.set_yscale("log")
        ax.set_xticks(range(len(order)))
        ax.set_xticklabels([s.replace("p5", ".5") for s in order])
        ax.set_title(met.replace("_", " "), fontsize=10)
    for j in range(len(show), axes.size):
        axes.flat[j].axis("off")
    if len(keys) > 1:
        axes.flat[0].legend(fontsize=8, frameon=False)
    if a.group == "band":
        title = (f"Hold-out error by training stage and design-space distance band, arm {a.arm} "
                 f"(bold = band {a.centre}, shaded = inter-quartile range; log scale)")
    else:
        spread_txt = {"band": "shaded band = inter-quartile range over designs",
                      "ci": f"shaded band = bootstrap 95% CI of the {a.centre}",
                      "lines": "one faint line per design",
                      "none": "designs not shown"}[a.spread]
        what = f"per-design change from {a.relative_to}" if a.relative_to else "hold-out error"
        scale = "" if (a.relative_to or a.scale == "linear") else "; log scale"
        title = f"{what[0].upper() + what[1:]} by training stage (bold = {a.centre} over designs, {spread_txt}{scale})"
    fig.suptitle(title, fontsize=12)
    fig.tight_layout()
    p = d / "figures" / f"{a.name}.png"
    fig.savefig(p, dpi=200)
    plt.close(fig)
    print(f"wrote {p}")


if __name__ == "__main__":
    main()
