"""
Post-process the linear-scorer inverse proposals with the SAME manual filter the
paper applies to our own loss-guided solutions (shared_utils.experiment_utils.
manual_filtering, constraints/default_all_cols.yaml, celltype_fraction=0.15,
margin_frac_bounds=0.5), and draw the same log1p clustermaps.

Ours   : project_folder/output/inverse/loss_guidance/bloodplus_inverse_fm (pure populations)
Linear : project_folder/revisions/R1.2_heldout/inverse_linear/proposals.csv
"""
import os, sys, json, argparse
from pathlib import Path
import numpy as np, pandas as pd, yaml
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "shared_utils"))
from experiment_utils import manual_filtering  # noqa: E402

TARGETS = ["late_MgkPro", "EryPro", "HSCs", "preProB"]
LIN_DIR = ROOT / "project_folder/revisions/R1.2_heldout/inverse_linear"
OURS_DIR = ROOT / "project_folder/output/inverse/loss_guidance/bloodplus_inverse_fm"


def load_cfg():
    with open(ROOT / "inverse/loss_guidance/config/annotation/default.yaml") as fb:
        protocol_cols = yaml.safe_load(fb)["protocol_columns"]
    with open(ROOT / "inverse/loss_guidance/config/constraints/default_all_cols.yaml") as fb:
        c = yaml.safe_load(fb)
    bounds = {p: (c["lbound_dict"][p], c["ubound_dict"][p]) for p in c["lbound_dict"]}
    return protocol_cols, bounds


def load_ours(protocol_cols):
    """Walk the paper's loop1 inverse runs, pure populations only."""
    out = {t: [] for t in TARGETS}
    for exp_folder in sorted(os.listdir(OURS_DIR)):
        if "pure" not in exp_folder:
            continue
        constraint_arm = exp_folder.split("-")[0]  # unconstrained / penalized_oxy_days / penalized_all_axes
        sched = exp_folder.split("-")[-1]
        ct_root = OURS_DIR / exp_folder
        for ct in os.listdir(ct_root):
            if ct not in TARGETS:
                continue
            for run in os.listdir(ct_root / ct):
                f = ct_root / ct / run / "candidates.csv"
                if not f.exists():
                    continue
                df = pd.read_csv(f)
                df["arm"] = constraint_arm
                df["scheduler"] = sched
                df["run_name"] = run
                out[ct].append(df)
    return {t: pd.concat(v, axis=0, ignore_index=True) for t, v in out.items() if v}


def load_linear(protocol_cols):
    d = pd.read_csv(LIN_DIR / "proposals.csv")
    d["arm"] = np.where(d.arm.str.startswith("guided"), "guided", "box")
    out = {}
    for t in TARGETS:
        s = d[d.target == t].copy()
        s[f"{t}_prop"] = s["linear_target_fraction"]
        s["run_name"] = (s.scheduler.astype(str) + "_l" + s.lmax.astype(str)
                         + "_s" + s.num_time_steps.astype(str))
        out[t] = s
    return out


def run_filter(df_dict, protocol_cols, bounds, extra_cols):
    keep = list(protocol_cols) + extra_cols
    frac = {t: 0.15 for t in df_dict}
    filt, annot = manual_filtering(
        df_dict=df_dict, bounds=bounds, columns_to_keep=keep,
        celltype_fraction=frac, margin_frac_bounds=0.5, protocol_cols=protocol_cols,
    )
    return filt, annot


def step_breakdown(df_dict, protocol_cols, bounds, extra_cols, source):
    """Re-run the gates sequentially to attribute each solution's first failure."""
    rows = []
    keep = list(protocol_cols) + extra_cols
    for t, df in df_dict.items():
        d = df.loc[:, keep + [f"{t}_prop"]].copy()
        n = len(d)
        step = pd.Series("pass", index=d.index)
        step[d[f"{t}_prop"] < 0.15] = "prop<0.15"
        ok = (d["o2_[%]"] > 5) & (d["o2_[%]"] < 25) & (d["days_of_culture"] > 12) & (d["days_of_culture"] < 20)
        step[(~ok) & (step == "pass")] = "o2/days"
        for p in protocol_cols:
            lo, hi = bounds[p]
            inb = (d[p] >= lo - lo * 0.5) & (d[p] <= hi + hi * 0.5)
            step[(~inb) & (step == "pass")] = f"bounds:{p}"
        vc = step.value_counts()
        for reason, k in vc.items():
            rows.append(dict(source=source, target=t, n_total=n, reason=reason, n=k, pct=100 * k / n))
    return pd.DataFrame(rows)


def heatmap(df, target, protocol_cols, path, title):
    if len(df) == 0:
        return False
    d = df.copy()
    if len(d) > 300:
        d = d.nlargest(300, f"{target}_prop")
    data = np.log1p(d.loc[:, protocol_cols].astype(float))
    data = data.loc[:, data.std(axis=0) > 0] if (data.std(axis=0) > 0).any() else data
    prop = d[f"{target}_prop"]
    norm = plt.Normalize(prop.min(), prop.max() if prop.max() > prop.min() else prop.min() + 1e-9)
    row_colors = prop.map(lambda x: plt.cm.viridis(norm(x)))
    g = sns.clustermap(data, figsize=(5, 4.5), row_cluster=len(d) > 1,
                       col_cluster=False, row_colors=row_colors,
                       xticklabels=True, yticklabels=False)
    g.fig.suptitle(title, y=1.02, fontsize=10)
    g.fig.savefig(path, dpi=300, bbox_inches="tight")
    plt.close(g.fig)
    return True


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(LIN_DIR / "postprocess"))
    a = ap.parse_args()
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    (out / "heatmaps").mkdir(exist_ok=True)

    protocol_cols, bounds = load_cfg()
    print("bounds:", {k: v for k, v in bounds.items()}, flush=True)

    lin = load_linear(protocol_cols)
    ours = load_ours(protocol_cols)
    print("loaded linear:", {t: len(v) for t, v in lin.items()}, flush=True)
    print("loaded ours  :", {t: len(v) for t, v in ours.items()}, flush=True)

    lin_extra = ["arm", "scheduler", "lmax", "num_time_steps", "nn_distance", "run_name"]
    our_extra = ["arm", "scheduler", "run_name", "loss"]

    # ---- filter, whole pools
    lin_f, _ = run_filter(lin, protocol_cols, bounds, lin_extra)
    our_f, _ = run_filter(ours, protocol_cols, bounds, our_extra)

    summary = []
    for t in TARGETS:
        for src, pool, filt in [("linear", lin, lin_f), ("ours", ours, our_f)]:
            if t not in pool:
                continue
            f = filt[t]
            summary.append(dict(source=src, target=t, n_proposals=len(pool[t]),
                                n_pass=len(f), pct_pass=100 * len(f) / max(len(pool[t]), 1),
                                n_unique_pass=len(f[protocol_cols].round(6).drop_duplicates()) if len(f) else 0,
                                max_prop=pool[t][f"{t}_prop"].max()))
    summary = pd.DataFrame(summary)
    summary.to_csv(out / "filter_summary.csv", index=False)
    print("\n=== SURVIVAL AFTER THE PAPER'S MANUAL FILTER ===")
    print(summary.round(3).to_string(index=False), flush=True)

    # ---- per-arm survival for the linear pool
    rows = []
    for t in TARGETS:
        for arm in ["guided", "box"]:
            sub = {t: lin[t][lin[t].arm == arm]}
            if len(sub[t]) == 0:
                continue
            f, _ = run_filter(sub, protocol_cols, bounds, lin_extra)
            rows.append(dict(target=t, arm=arm, n=len(sub[t]), n_pass=len(f[t]),
                             pct_pass=100 * len(f[t]) / len(sub[t])))
    for t in TARGETS:
        if t not in ours:
            continue
        for arm in sorted(ours[t].arm.unique()):
            sub = {t: ours[t][ours[t].arm == arm]}
            f, _ = run_filter(sub, protocol_cols, bounds, our_extra)
            rows.append(dict(target=t, arm="ours:" + arm, n=len(sub[t]), n_pass=len(f[t]),
                             pct_pass=100 * len(f[t]) / len(sub[t])))
    per_arm = pd.DataFrame(rows)
    per_arm.to_csv(out / "filter_summary_per_arm.csv", index=False)
    print("\n=== PER ARM ===")
    print(per_arm.round(2).to_string(index=False), flush=True)

    # ---- why things fail
    bd = pd.concat([step_breakdown(lin, protocol_cols, bounds, lin_extra, "linear"),
                    step_breakdown(ours, protocol_cols, bounds, our_extra, "ours")])
    bd.to_csv(out / "failure_reasons.csv", index=False)
    print("\n=== FIRST FAILING GATE (% of pool) ===")
    piv = bd.pivot_table(index=["source", "target"], columns="reason", values="pct", fill_value=0)
    print(piv.round(1).to_string(), flush=True)

    # ---- save surviving solutions
    for t in TARGETS:
        if t in lin_f and len(lin_f[t]):
            lin_f[t].to_csv(out / f"linear_pass_{t}.csv", index=False)
        if t in our_f and len(our_f[t]):
            our_f[t].to_csv(out / f"ours_pass_{t}.csv", index=False)

    # ---- heatmaps
    made = []
    for t in TARGETS:
        for src, filt, pool in [("linear", lin_f, lin), ("ours", our_f, ours)]:
            if t not in pool:
                continue
            f = filt[t]
            if len(f):
                ok = heatmap(f, t, protocol_cols, out / "heatmaps" / f"{src}_{t}_filtered.png",
                             f"{src} — {t} — {len(f)} solutions passing filter")
                made.append((src, t, "filtered", len(f), ok))
            else:
                top = pool[t].nlargest(100, f"{t}_prop")
                ok = heatmap(top, t, protocol_cols, out / "heatmaps" / f"{src}_{t}_NOPASS_top100.png",
                             f"{src} — {t} — 0 pass filter; top 100 unfiltered")
                made.append((src, t, "NO SURVIVORS (top100 shown)", 0, ok))
    print("\n=== HEATMAPS ===")
    for m in made:
        print(m, flush=True)
    print("\nwrote to", out, flush=True)


if __name__ == "__main__":
    main()
