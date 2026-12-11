"""Select the best forward-model configuration of a search from the runs' summaries (R1.2.v).

Every training run writes `<run>_run_summary.json` (scripts/forward/train/train_flow_matching.py): the
validation history of the pooled ("all_conditions") metrics, the full resolved config, the data file and
the git commit. This script collects the summaries of one search, checks that all runs used the same data
file, ranks them on the selection metric (lower is better) and writes:
  - ranking.csv: one row per run with its score and the searched hyperparameters;
  - best_config.json: the winner's run name, score, checkpoint and the hyperparameter overrides needed to
    retrain it (the frozen-configuration arm), plus the selection rule used.
The selection rule is fixed in advance: `mean_last_k` = mean over the last k (default 3) validation steps (default),
or `last` = value at the last validation step. Runs without a score are listed and excluded.
Writes only to --out-dir.
"""

import argparse
import glob
import json
import logging
import math
from pathlib import Path

import pandas as pd
import yaml

log = logging.getLogger("select_best")


def get_dotted(d, key):
    for part in key.split("."):
        if not isinstance(d, dict) or part not in d:
            return None
        d = d[part]
    return d


def score_of(summary, metric, rule, k):
    values = [h[metric] for h in summary.get("validation_history", []) if metric in h]
    values = [v for v in values if v is not None and math.isfinite(v)]
    if not values:
        return math.nan
    if rule == "last":
        return values[-1]
    return sum(values[-k:]) / len(values[-k:])


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--summaries", required=True, nargs="+",
                    help="run summary files or glob patterns (quote globs), e.g. '<dump_root>/*/*_run_summary.json'")
    ap.add_argument("--hparams-yaml", required=True, help="the hparams_search config whose params were searched")
    ap.add_argument("--metric", default="all_conditions_wasserstein_distance")
    ap.add_argument("--rule", choices=["last", "mean_last_k"], default="mean_last_k")
    ap.add_argument("--k", type=int, default=3)
    ap.add_argument("--expect-runs", type=int, default=None, help="warn if the number of runs differs")
    ap.add_argument("--out-dir", required=True)
    a = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    out = Path(a.out_dir)
    out.mkdir(parents=True, exist_ok=True)

    files = sorted({f for pat in a.summaries for f in glob.glob(pat)})
    if not files:
        raise FileNotFoundError(f"no run summaries match {a.summaries}")
    params = list(yaml.safe_load(open(a.hparams_yaml))["hydra"]["sweeper"]["params"].keys())

    rows, summaries = [], {}
    for f in files:
        s = json.load(open(f))
        summaries[s["run_name"]] = s
        row = {"run_name": s["run_name"], "score": score_of(s, a.metric, a.rule, a.k),
               "n_validations": len(s.get("validation_history", [])), "h5ad_path": s.get("h5ad_path"),
               "checkpoint": s.get("checkpoint"), "slim": s.get("slim_checkpoint"),
               "git_commit": s.get("git_commit"), "summary_file": f}
        row.update({p: get_dotted(s["config"], p) for p in params})
        rows.append(row)
    df = pd.DataFrame(rows)

    data_files = df["h5ad_path"].unique().tolist()
    if len(data_files) != 1:
        raise ValueError(f"runs of one search must share one data file, found: {data_files}")
    if a.expect_runs is not None and len(df) != a.expect_runs:
        log.warning(f"expected {a.expect_runs} runs, found {len(df)}")
    missing = df[df["score"].isna()]
    if len(missing):
        log.warning(f"runs without a valid score (excluded): {missing['run_name'].tolist()}")
    ranked = df.dropna(subset=["score"]).sort_values("score").reset_index(drop=True)
    if ranked.empty:
        raise ValueError("no run has a valid score")
    ranked.insert(0, "rank", range(1, len(ranked) + 1))
    pd.concat([ranked, missing]).to_csv(out / "ranking.csv", index=False)

    best = ranked.iloc[0]
    best_cfg = summaries[best["run_name"]]["config"]
    overrides = {p: get_dotted(best_cfg, p) for p in params}
    result = {"run_name": best["run_name"], "score": float(best["score"]), "metric": a.metric,
              "rule": a.rule, "k": a.k if a.rule == "mean_last_k" else None,
              "n_runs": int(len(df)), "n_scored": int(len(ranked)), "data_file": data_files[0],
              "checkpoint": best["checkpoint"], "git_commit": best["git_commit"],
              "hparam_overrides": overrides,
              "hydra_override_args": [f"{p}={v}" for p, v in overrides.items()]}
    json.dump(result, open(out / "best_config.json", "w"), indent=2, default=str)
    show = ["rank", "run_name", "score", "n_validations"] + params
    log.info(f"\n{ranked[show].head(10).to_string(index=False)}")
    log.info(f"best: {best['run_name']} ({a.metric} = {best['score']:.5g}, rule {a.rule}) -> {out}")


if __name__ == "__main__":
    main()
