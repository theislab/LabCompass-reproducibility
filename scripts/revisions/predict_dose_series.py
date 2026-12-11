"""Forward-model prediction for a dose series of one design parameter on a base recipe.

Default: the 210 recipe (UM171 70 nM + butyzamide 100 nM, O2 20%, 14 days, all else 0) with
UM171 at 0, 15, 35 and 70 nM, using the Loop 4 forward model as used in the paper
(paths=loop4_replicate: fast-gorge-13 FlowMatching + easy-monkey-341 classifier,
annotation=bloodplus_loop3). For each dose and seed, cells are generated with the same settings as
the paper analyses (1,000 Euler steps); the readout is the mean classifier probability per cell type
over the generated cells (and, for reference, the argmax proportions). Seeds are generation seeds:
their spread is synthetic sampling variability. Writes only to --out-dir.
"""

import argparse
import json
import logging
import os
import sys
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd
import torch
from sklearn.preprocessing import LabelEncoder

REPO = Path(__file__).resolve().parents[2]
os.environ["REPO_ROOT"] = str(REPO)
sys.path.insert(0, str(REPO / "shared_utils"))
import hydra  # noqa: E402
from experiment_utils import generate_with_condition, get_forward_model  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import seaborn as sns  # noqa: E402

log = logging.getLogger("dose")
BASE_210 = {"gm-csf_[ng_ml]": 0, "tpo_[ng_ml]": 0, "sr1_[nm]": 0, "um171_[nm]": 70, "um729_[µm]": 0,
            "scf_[ng_ml]": 0, "butyzamide_[nm]": 100, "retinoic_acid_[µm]": 0, "ldl_[ng_ml]": 0,
            "il3_[ng_ml]": 0, "o2_[%]": 20, "days_of_culture": 14, "il7_[ng_ml]": 0, "mcsf_[ng_ml]": 0,
            "ly_cocktail_[ul/well]": 0}
MGK_ERY = ["late_MgkPro", "MgKEryPro1", "MgKEryPro2", "EryPro"]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--param", default="um171_[nm]")
    ap.add_argument("--doses", default="0,15,35,70")
    ap.add_argument("--paths", default="loop4_replicate")
    ap.add_argument("--annotation", default="bloodplus_loop3")
    ap.add_argument("--cell-type-column", default="cell_type")
    ap.add_argument("--seeds", default="0,1,2,3,4")
    ap.add_argument("--num-samples", type=int, default=20_000)
    ap.add_argument("--num-time-steps", type=int, default=1000)
    a = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    out = Path(a.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    doses = [float(x) for x in a.doses.split(",")]
    seeds = [int(s) for s in a.seeds.split(",")]

    with hydra.initialize_config_dir(config_dir=str(REPO / "inverse/loss_guidance/config"), version_base=None):
        cfg = hydra.compose(config_name="run_inverse", overrides=[f"annotation={a.annotation}", f"paths={a.paths}"])
    cols = list(cfg.annotation.protocol_columns)
    if set(cols) != set(BASE_210) or a.param not in cols:
        raise ValueError(f"protocol columns {cols} do not match the base recipe / parameter {a.param}")
    conds = []
    for d in doses:
        rec = dict(BASE_210)
        rec[a.param] = d
        conds.append([rec[c] for c in cols])
    conds = np.asarray(conds, dtype=float)
    log.info(f"columns: {cols}")
    log.info(f"conditions:\n{pd.DataFrame(conds, columns=cols, index=doses)}")

    fwd, (fm, clf) = get_forward_model(cfg, logger=log)
    fm.velocity_field.eval()
    clf.target_prediction_model.eval()
    classes = np.array(LabelEncoder().fit(clf.train_data.adata.obs[a.cell_type_column].values).classes_.tolist())

    rows = []
    for s in seeds:
        torch.manual_seed(s)
        np.random.seed(s)
        pred = generate_with_condition(np.log1p(conds), fwd, a.num_time_steps,
                                       {"method": "euler", "atol": 5e-5, "rtol": 5e-5}, None,
                                       num_samples=a.num_samples, logger=log, cell_type_column=a.cell_type_column)
        probs = pred["ct_probs"]  # (num_samples, n_doses, n_classes)
        for i, d in enumerate(doses):
            mean_p = probs[:, i].mean(0)
            argmax = np.bincount(probs[:, i].argmax(1), minlength=len(classes)) / probs.shape[0]
            for c, mp, am in zip(classes, mean_p, argmax):
                rows.append({"seed": s, "dose": d, "cell_type": c, "mean_prob": float(mp), "argmax_prop": float(am)})
        log.info(f"seed {s} done")

    df = pd.DataFrame(rows)
    df.to_csv(out / "predicted_composition_per_seed.csv", index=False)
    agg = df.groupby(["dose", "cell_type"])[["mean_prob", "argmax_prop"]].agg(["mean", "std"])
    agg.to_csv(out / "predicted_composition_summary.csv")
    key = df[df["cell_type"] == "late_MgkPro"].groupby("dose")["mean_prob"].agg(["mean", "std"]).rename(
        columns=lambda c: f"MgkPro_{c}")
    me = df[df["cell_type"].isin(MGK_ERY)].groupby(["dose", "seed"])["mean_prob"].sum().groupby("dose").agg(["mean", "std"])
    key = key.join(me.rename(columns=lambda c: f"MgkEry_{c}"))
    key.to_csv(out / "mgk_summary.csv")
    log.info(f"\n{key}")
    json.dump({"args": vars(a), "columns": cols, "base_recipe": BASE_210, "classes": classes.tolist(),
               "fm": str(cfg.paths.perturbation_prediction_path), "clf": str(cfg.paths.ct_classifier_path)},
              open(out / "run_info.json", "w"), indent=2)

    sns.set_style("white")
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.6))
    for ax, col, lab in ((axes[0], "MgkPro", "Predicted MgkPro"), (axes[1], "MgkEry", "Predicted Mgk-Ery")):
        ax.errorbar(key.index, key[f"{col}_mean"], yerr=key[f"{col}_std"], marker="o", color="#3a4f6a", capsize=3)
        ax.set_xlabel(a.param.replace("_", " "))
        ax.set_ylabel(lab + " (mean probability)")
        ax.set_xticks(doses)
        sns.despine(ax=ax)
    fig.suptitle(f"{a.paths}: 210 recipe, varying {a.param}", fontsize=10)
    fig.tight_layout()
    for ext in ("png", "svg"):
        fig.savefig(out / f"mgk_vs_dose.{ext}", dpi=300, bbox_inches="tight")
    log.info(f"done -> {out}")


if __name__ == "__main__":
    main()
