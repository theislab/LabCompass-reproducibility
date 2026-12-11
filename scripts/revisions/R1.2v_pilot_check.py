"""Post-training check of the R1.2.v pilot run.

Finds the newest run summary under --run-root, then checks:
  1. the run summary (selection metric, number of validation points, data file, slim flag);
  2. the checkpoint file and its size;
  3. that the slim checkpoint loads through the evaluation path (get_forward_model, with the
     `easy-monkey-341` classifier) and generates cells for the nine hold-out designs.
The pilot is trained for a few thousand steps only, so the generated compositions are not meaningful;
only that the pipeline runs end to end is checked. Writes only to --out-dir.
"""

import argparse
import glob
import json
import logging
import os
import sys
from pathlib import Path

import anndata as ad
import numpy as np
import pandas as pd
import torch
from sklearn.preprocessing import LabelEncoder

REPO = Path(__file__).resolve().parents[2]
os.environ["REPO_ROOT"] = str(REPO)
sys.path.insert(0, str(REPO / "shared_utils"))
import hydra  # noqa: E402
from experiment_utils import generate_with_condition, get_forward_model  # noqa: E402

log = logging.getLogger("pilot_check")
PROTOCOL_COLUMNS = ["gm-csf_[ng_ml]", "tpo_[ng_ml]", "sr1_[nm]", "um171_[nm]", "um729_[µm]",
                    "scf_[ng_ml]", "butyzamide_[nm]", "retinoic_acid_[µm]", "ldl_[ng_ml]",
                    "il3_[ng_ml]", "o2_[%]", "days_of_culture", "il7_[ng_ml]", "mcsf_[ng_ml]",
                    "ly_cocktail_[ul/well]"]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run-root", required=True, help="checkpoint root of the pilot (searched recursively)")
    ap.add_argument("--test-h5ad", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--num-samples", type=int, default=2000)
    ap.add_argument("--num-time-steps", type=int, default=100)
    a = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    out = Path(a.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    report = {}

    summaries = sorted(glob.glob(f"{a.run_root}/**/*_run_summary.json", recursive=True), key=os.path.getmtime)
    if not summaries:
        raise FileNotFoundError(f"no run summary under {a.run_root}")
    s = json.load(open(summaries[-1]))
    report["summary_file"] = summaries[-1]
    report["summary"] = {k: s[k] for k in ("run_name", "selection_metric", "score", "checkpoint",
                                            "slim_checkpoint", "h5ad_path", "git_commit")}
    report["n_validation_points"] = len(s["validation_history"])
    report["validation_history"] = s["validation_history"]
    ckpt = s["checkpoint"]
    report["checkpoint_size_gb"] = os.path.getsize(ckpt) / 1e9
    log.info(json.dumps({k: v for k, v in report.items() if k != "validation_history"}, indent=2, default=str))

    with hydra.initialize_config_dir(config_dir=str(REPO / "inverse/loss_guidance/config"), version_base=None):
        cfg = hydra.compose(config_name="run_inverse",
                            overrides=["annotation=bloodplus_loop3", "paths=loop4_replicate",
                                       f"paths.perturbation_prediction_path={ckpt}"])
    cols = list(cfg.annotation.protocol_columns)
    if cols != PROTOCOL_COLUMNS:
        raise ValueError(f"unexpected protocol columns {cols}")
    fwd, (fm, clf) = get_forward_model(cfg, logger=log)
    fm.velocity_field.eval()
    clf.target_prediction_model.eval()
    classes = LabelEncoder().fit(clf.train_data.adata.obs["cell_type"].values).classes_.tolist()

    obs = ad.read_h5ad(a.test_h5ad, backed="r").obs
    rec = obs.groupby(obs["experiment_number"].astype(int))[PROTOCOL_COLUMNS].first().astype(float)
    log.info(f"hold-out recipes:\n{rec}")
    torch.manual_seed(0)
    np.random.seed(0)
    pred = generate_with_condition(np.log1p(rec.values), fwd, a.num_time_steps,
                                   {"method": "euler", "atol": 5e-5, "rtol": 5e-5}, None,
                                   num_samples=a.num_samples, logger=log, cell_type_column="cell_type")
    probs = pred["ct_probs"]  # (num_samples, n_designs, n_classes)
    comp = pd.DataFrame(probs.mean(0), index=rec.index, columns=classes)
    comp.to_csv(out / "pilot_predicted_composition.csv")
    report["generated"] = {"n_designs": int(probs.shape[1]), "cells_per_design": int(probs.shape[0]),
                           "finite": bool(np.isfinite(probs).all())}
    json.dump(report, open(out / "pilot_check.json", "w"), indent=2, default=str)
    log.info(f"generation OK: {report['generated']}; top cell types per design:\n"
             f"{comp.idxmax(1).to_string()}")
    log.info(f"done -> {out}")


if __name__ == "__main__":
    main()
