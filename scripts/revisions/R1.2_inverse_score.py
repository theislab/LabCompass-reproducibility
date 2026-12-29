"""
Score the inverse proposals with an independent forward model.

Each model's opinion of its own proposal is exactly what is in question, so both sets
of recipes are handed to the same referee: the released Loop 4 forward model
(fast-gorge-13) paired with easy-monkey-341, the SAME classifier the linear model was
trained on, so the verdicts sit on the scale used everywhere else in this analysis.

Also scores the 103 measured Loop 1 recipes, whose true composition is known, so the
referee's own calibration can be read off the same figure.

The Loop 4 model takes 15 protocol columns; proposals carry the 12 Loop 1 ones, so
il7 / mcsf / ly_cocktail are zero-filled (their value in every Loop 1 experiment).
"""
import argparse, json, logging, os, sys
from pathlib import Path
import numpy as np, pandas as pd

REPO = Path(__file__).resolve().parents[2]
os.environ["REPO_ROOT"] = str(REPO)
sys.path.insert(0, str(REPO / "shared_utils"))
import hydra  # noqa: E402
import torch  # noqa: E402
import scanpy as sc  # noqa: E402
from sklearn.preprocessing import LabelEncoder  # noqa: E402
from experiment_utils import generate_with_condition, get_forward_model  # noqa: E402

log = logging.getLogger("R1.2-inverse-score")
TARGETS = ["late_MgkPro", "EryPro", "HSCs", "preProB"]
LIN = REPO / "project_folder/revisions/R1.2_heldout/inverse_linear"
POST = LIN / "postprocess"
OURS_DIR = REPO / "project_folder/output/inverse/loss_guidance/bloodplus_inverse_fm"
LOOP1_COLS = ["gm-csf_[ng_ml]", "tpo_[ng_ml]", "sr1_[nm]", "um171_[nm]", "um729_[µm]",
              "scf_[ng_ml]", "butyzamide_[nm]", "retinoic_acid_[µm]", "ldl_[ng_ml]",
              "il3_[ng_ml]", "o2_[%]", "days_of_culture"]


def compose():
    with hydra.initialize(version_base=None, config_path="../../inverse/loss_guidance/config"):
        return hydra.compose(config_name="run_inverse",
                             overrides=["annotation=bloodplus_loop3", "paths=loop4_replicate"])


def load_ours_pool(target):
    """Filtered survivors if the post-processing kept any, else the raw pool."""
    f = POST / f"ours_pass_{target}.csv"
    if f.exists():
        return pd.read_csv(f), "filtered"
    frames = []
    for exp in sorted(os.listdir(OURS_DIR)):
        if "pure" not in exp:
            continue
        ct_root = OURS_DIR / exp / target
        if not ct_root.exists():
            continue
        for run in os.listdir(ct_root):
            p = ct_root / run / "candidates.csv"
            if p.exists():
                d = pd.read_csv(p)
                d["arm"] = exp.split("-")[0]
                frames.append(d[LOOP1_COLS + [f"{target}_prop", "arm"]])
    return pd.concat(frames, ignore_index=True), "unfiltered"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--top-n", type=int, default=100)
    ap.add_argument("--num-samples", type=int, default=350)
    ap.add_argument("--num-time-steps", type=int, default=100)
    ap.add_argument("--chunk", type=int, default=60)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out", default=str(LIN / "scored"))
    a = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(a.seed); np.random.seed(a.seed)

    cfg = compose()
    protocol_cols = list(cfg.annotation.protocol_columns)
    log.info(f"forward model expects {len(protocol_cols)} protocol columns: {protocol_cols}")
    extra = [c for c in protocol_cols if c not in LOOP1_COLS]
    log.info(f"zero-filled for Loop 1 recipes: {extra}")

    # ---------- assemble the recipes to score ----------
    lin = pd.read_csv(LIN / "proposals.csv")
    lin["arm"] = np.where(lin.arm.str.startswith("guided"), "guided", "box")
    rows = []
    for t in TARGETS:
        f = POST / f"linear_pass_{t}.csv"
        pool = pd.read_csv(f) if f.exists() else lin[lin.target == t].rename(
            columns={"linear_target_fraction": f"{t}_prop"})
        tag = "filtered" if f.exists() else "unfiltered"
        for arm, s in pool.groupby("arm"):
            s = s.drop_duplicates(subset=LOOP1_COLS).nlargest(a.top_n, f"{t}_prop")
            blk = s[LOOP1_COLS].copy()
            blk["source"] = "linear"; blk["arm"] = arm; blk["target"] = t
            blk["self_claim"] = s[f"{t}_prop"].values; blk["pool"] = tag
            rows.append(blk)
        op, otag = load_ours_pool(t)
        op = op.drop_duplicates(subset=LOOP1_COLS).nlargest(a.top_n, f"{t}_prop")
        blk = op[LOOP1_COLS].copy()
        blk["source"] = "ours"; blk["arm"] = "ours"; blk["target"] = t
        blk["self_claim"] = op[f"{t}_prop"].values; blk["pool"] = otag
        rows.append(blk)

    meas = pd.read_csv(LIN / "measured_designs.csv")
    blk = meas[LOOP1_COLS].copy()
    blk["source"] = "measured"; blk["arm"] = "measured"; blk["target"] = "-"
    blk["self_claim"] = np.nan; blk["pool"] = "measured"
    blk["design"] = meas["design"].values
    rows.append(blk)

    R = pd.concat(rows, ignore_index=True)
    R["design"] = R.get("design", pd.Series(np.nan, index=R.index))
    log.info(f"{len(R)} recipes to score:\n{R.groupby(['source','target','arm']).size().to_string()}")

    # ---------- the referee ----------
    fwd, (fm, clf) = get_forward_model(cfg, logger=log)
    classes = np.array(LabelEncoder().fit(
        clf.train_data.adata.obs["cell_type"].values).classes_.tolist())
    log.info(f"{len(classes)} classes")

    cond = pd.DataFrame(0.0, index=R.index, columns=protocol_cols)
    for c in LOOP1_COLS:
        cond[c] = R[c].values

    comp = np.zeros((len(R), len(classes)))
    for i in range(0, len(R), a.chunk):
        sl = slice(i, min(i + a.chunk, len(R)))
        pred = generate_with_condition(np.log1p(cond.iloc[sl].values), fwd, a.num_time_steps,
                                       {"method": "euler", "atol": 5e-5, "rtol": 5e-5}, None,
                                       num_samples=a.num_samples, logger=None,
                                       cell_type_column="cell_type")
        lab = pred["ct_probs"].argmax(-1)                      # (n_samples, n_recipes)
        lab = lab.T if lab.shape[0] != (sl.stop - sl.start) else lab
        for j in range(lab.shape[0]):
            comp[i + j] = np.bincount(lab[j], minlength=len(classes)) / lab.shape[1]
        log.info(f"scored {sl.stop}/{len(R)}")

    C = pd.DataFrame(comp, columns=classes)
    R = pd.concat([R.reset_index(drop=True), C], axis=1)
    R["forward_verdict"] = [r[r.target] if r.target in classes else np.nan
                            for _, r in R.iterrows()]
    R.to_csv(Path(a.out) / "scored_recipes.csv", index=False)

    # ---------- referee calibration on the measured recipes ----------
    cal = REPO / "project_folder/revisions/R1.2_heldout/inverse_linear/calibration/measured_per_design_composition.csv"
    if cal.exists():
        truth = pd.read_csv(cal, index_col=0)
        mm = R[R.source == "measured"].set_index("design")
        both = truth.index.intersection(mm.index)
        print("\n=== REFEREE CALIBRATION on measured recipes (Pearson r, n=%d) ===" % len(both))
        for t in TARGETS:
            x, y = truth.loc[both, t].values, mm.loc[both, t].values
            r = np.corrcoef(x, y)[0, 1] if len(both) > 2 else np.nan
            print(f"{t:12s} r={r:.3f}  measured max={x.max():.3f}  referee max={y.max():.3f}  "
                  f"mean abs err={np.abs(x - y).mean():.4f}", flush=True)

    print("\n=== SELF-CLAIM vs FORWARD VERDICT ===")
    s = R[R.source != "measured"].groupby(["target", "source", "arm"]).agg(
        n=("self_claim", "size"), self_claim=("self_claim", "mean"),
        verdict_mean=("forward_verdict", "mean"), verdict_max=("forward_verdict", "max"))
    s["optimism"] = s.self_claim - s.verdict_mean
    print(s.round(4).to_string(), flush=True)
    s.to_csv(Path(a.out) / "self_claim_vs_verdict.csv")
    print("\nwrote to", a.out, flush=True)


if __name__ == "__main__":
    main()
