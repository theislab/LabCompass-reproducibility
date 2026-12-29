"""
Calibration check for the inverse comparison.

What fraction of each target cell type do the MEASURED Loop 1 experiments actually
reach?  Labels come from the same classifier (easy-monkey-341) that the linear model
was trained to reproduce and that our forward model feeds into, so the measured
fractions, our model's claims and the linear model's claims are all on one scale.

Writes per-design measured fractions and a comparison against the two models'
best achievable claims.
"""
import os, sys, json
from pathlib import Path
import numpy as np, pandas as pd, scanpy as sc, torch, hydra
from sklearn.preprocessing import LabelEncoder

REPO = Path(__file__).resolve().parents[2]
os.environ["REPO_ROOT"] = str(REPO)
sys.path.insert(0, str(REPO / "shared_utils"))

from labcompass.models import TargetPredictionModel  # noqa: E402

COLUMN = "cell_type"
DATA = "project_folder/output/loops/data/loop1/adata_500k.h5ad"
TARGETS = ["late_MgkPro", "EryPro", "HSCs", "preProB"]
OUT = REPO / "project_folder/revisions/R1.2_heldout/inverse_linear/calibration"
LIN = REPO / "project_folder/revisions/R1.2_heldout/inverse_linear"


def compose():
    with hydra.initialize(version_base=None, config_path="../../inverse/loss_guidance/config"):
        return hydra.compose(config_name="run_inverse",
                             overrides=["annotation=bloodplus", "paths=loop1"])


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    cfg = compose()
    scatter_cols = list(cfg.annotation.scatter_columns)

    adata = sc.read_h5ad(REPO / DATA)
    design = adata.obs["experiment_number"].astype(int).values
    print(f"{adata.n_obs} cells, {len(set(design))} designs", flush=True)

    clf = TargetPredictionModel.load(cfg.paths.ct_classifier_path)
    clf.target_prediction_model.eval()
    tad = clf.train_data.adata
    classes = np.array(LabelEncoder().fit(tad.obs[COLUMN].values).classes_.tolist())
    ch_c, sc_c = tad.uns["X_channel_params"], tad.uns["X_scatter_params"]
    dev = getattr(clf, "device", "cpu")
    cidx = pd.Index(adata.var_names.astype(str)).get_indexer(tad.var_names.astype(str))
    assert (cidx >= 0).all(), "markers missing"
    xx = np.concatenate([(np.asarray(adata.X)[:, cidx] - ch_c["mean"]) / ch_c["std"],
                         (adata.obs[scatter_cols].astype(float).values - sc_c["mean"]) / sc_c["std"]], 1)
    y = np.concatenate([clf.predict(torch.from_numpy(xx[i:i + 8192].astype(np.float32)).to(dev))
                        [COLUMN].argmax(1).cpu().numpy() for i in range(0, len(xx), 8192)])
    print(f"classified {len(y)} measured cells", flush=True)

    # ---- per-design measured composition
    df = pd.DataFrame({"design": design, "cls": classes[y]})
    comp = (df.groupby("design")["cls"].value_counts(normalize=True)
              .unstack(fill_value=0.0).reindex(columns=classes, fill_value=0.0))
    comp.to_csv(OUT / "measured_per_design_composition.csv")

    print("\n=== MEASURED per-design fractions across the 122 Loop 1 designs ===")
    stats = pd.DataFrame({
        "mean": comp.mean(), "median": comp.median(), "p90": comp.quantile(0.90),
        "max": comp.max(), "argmax_design": comp.idxmax(),
        "n_designs_over_15pct": (comp >= 0.15).sum(),
    })
    print(stats.loc[TARGETS].round(4).to_string(), flush=True)
    print("\n--- all 24 classes, max over designs ---")
    print(stats.sort_values("max", ascending=False)[["max", "argmax_design", "n_designs_over_15pct"]]
          .round(4).to_string(), flush=True)
    stats.to_csv(OUT / "measured_target_stats.csv")

    # ---- top designs per target
    print("\n=== top 5 measured designs per target ===")
    rows = []
    for t in TARGETS:
        s = comp[t].nlargest(5)
        for d, v in s.items():
            rows.append(dict(target=t, design=int(d), measured_fraction=round(float(v), 4)))
        print(f"{t}: " + ", ".join(f"{int(d)}={v:.3f}" for d, v in s.items()), flush=True)
    pd.DataFrame(rows).to_csv(OUT / "measured_top_designs.csv", index=False)

    # ---- confront with what each model claims is reachable
    lin = pd.read_csv(LIN / "proposals.csv")
    post = LIN / "postprocess"
    cmp_rows = []
    for t in TARGETS:
        lin_max = float(lin[lin.target == t]["linear_target_fraction"].max())
        ours_max = np.nan
        f = post / f"ours_pass_{t}.csv"
        if f.exists():
            ours_max = float(pd.read_csv(f)[f"{t}_prop"].max())
        cmp_rows.append(dict(target=t,
                             measured_max=round(float(comp[t].max()), 4),
                             measured_p90=round(float(comp[t].quantile(0.9)), 4),
                             linear_claims_max=round(lin_max, 4),
                             ours_claims_max=None if np.isnan(ours_max) else round(ours_max, 4)))
    cmp = pd.DataFrame(cmp_rows)
    cmp.to_csv(OUT / "calibration_comparison.csv", index=False)
    print("\n=== CALIBRATION: measured ceiling vs model claims ===")
    print(cmp.to_string(index=False), flush=True)
    print("\nwrote to", OUT, flush=True)


if __name__ == "__main__":
    main()
