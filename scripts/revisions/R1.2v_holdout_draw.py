"""Eligibility and stratified draw of the R1.2.v hold-out (Loop 0 / screen designs only).

Design space: log_max normalization (doses log1p / max log1p; O2 and days linear min-max), Euclidean,
as in R1.2v_design_distances.py.
Rules:
  1. Screen designs only. A screen design is ineligible if a non-screen training design (Loops 1-4)
     lies within tau of it (holding it out would pull a loop design out). Screen designs within tau
     of each other form a cluster that is held out as a whole.
  2. Every parameter that is non-zero somewhere in D1 keeps non-zero training designs in D1.
  3. For every parameter, the D1 training range (min, max, and min non-zero value) is unchanged,
     so held-out values are interpolations.
  4. At most --max-per-run held-out designs per run, from at least --min-runs runs.
  5. (Downstream) held-out designs are removed from training and validation.
  6. Distances to the training set are recomputed per stage after the draw.
Bands: mean 3-NN distance to the D4 pool, excluding the design's own cluster; near < q_low and
far >= q_high quantiles of the pool distribution, medium in between. Draw: seeded random draws of
n clusters per band, rejecting draws that break a rule; among valid draws, keep the one with the
most runs, then the largest minimum pairwise distance between held-out designs.
Writes only to --out-dir.
"""

import argparse
import importlib.util
import json
import logging
from collections import Counter
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd
from scipy.sparse.csgraph import connected_components
from scipy.spatial.distance import pdist, squareform

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import seaborn as sns  # noqa: E402
from sklearn.manifold import MDS  # noqa: E402

_spec = importlib.util.spec_from_file_location(
    "design_distances", Path(__file__).resolve().parent / "R1.2v_design_distances.py")
dd = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(dd)
PARAMS, RUN_COLORS = dd.PARAMS, dd.RUN_COLORS

log = logging.getLogger("R1.2v_holdout")
SCREEN_RUNS = ["JAR02", "LPHO03a", "LPHO03b", "LPHO04", "LPHO05", "JAR03"]
PROSPECTIVE_RUN = "LPHO015"
# paper-critical designs: Loop 1 (205-210) and the Loop 2 held-out designs (248-251)
PAPER_CRITICAL = list(range(205, 211)) + list(range(248, 252))
STAGES = {"D1": ["LPHO012"], "D2": ["LPHO012", "LPHO014:239-247"], "D2.5": ["LPHO012", "LPHO014:239-251"],
          "D3": ["LPHO012", "LPHO014:239-258"], "D4": ["LPHO012", "LPHO014:239-259"]}
K = 3


def stage_members(runs):
    """Loop designs per stage (screen designs are added separately)."""
    idx = runs.index
    out = {}
    for st, parts in STAGES.items():
        m = pd.Series(False, index=idx)
        for p in parts:
            if ":" in p:
                run, rng = p.split(":")
                lo, hi = map(int, rng.split("-"))
                m |= (runs == run) & (idx >= lo) & (idx <= hi)
            else:
                m |= runs == p
        out[st] = m
    return out


def knn(D, rows, cols, k=K):
    sub = D[np.ix_(rows, cols)]
    return np.sort(sub, axis=1)[:, :k].mean(1)


def ranges(P):
    nz = P.where(P > 0)
    return pd.DataFrame({"min": P.min(), "max": P.max(), "min_nonzero": nz.min(), "any_nonzero": (P > 0).any()})


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--designs", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--tau", type=float, default=0.10)
    ap.add_argument("--n-per-band", type=int, default=4)
    ap.add_argument("--q-low", type=float, default=1 / 3)
    ap.add_argument("--q-high", type=float, default=0.80)
    ap.add_argument("--max-per-run", type=int, default=2)
    ap.add_argument("--min-runs", type=int, default=4)
    ap.add_argument("--n-draws", type=int, default=20000)
    ap.add_argument("--min-loop-proximal", type=int, default=0,
                    help="minimum number of held-out designs whose nearest D4 training design was added in Loops 2-4")
    ap.add_argument("--proximal-metric", choices=["nn1", "nn3"], default="nn1",
                    help="loop-proximal if a Loop 2-4 design is the nearest (nn1) or among the 3 nearest (nn3)")
    ap.add_argument("--count-by-cluster", action="store_true",
                    help="band quotas count distinct recipes (clusters) instead of designs")
    ap.add_argument("--protect-critical-neighbours", action="store_true",
                    help="rule 3: a screen design is ineligible if its nearest D4 training design is paper-critical")
    ap.add_argument("--fixed", default=None,
                    help="comma-separated designs: check this hold-out against every rule instead of drawing")
    ap.add_argument("--no-neighbour-holdout", action="store_true",
                    help="reject draws where a held-out design is among the 3 nearest neighbours of another")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    out = Path(a.out_dir)
    out.mkdir(parents=True, exist_ok=True)

    des = pd.read_csv(a.designs).set_index("experiment_number").sort_index()
    P = des[PARAMS].astype(float)
    runs = des["experiment_id"]
    F = dd.normalizations(P)["log_max"]
    D = squareform(pdist(F.values))
    idx = P.index
    screen = runs.isin(SCREEN_RUNS).values
    loops = stage_members(runs)
    loop_d4 = loops["D4"].values
    pool = screen | loop_d4
    if (runs[pool & ~screen].nunique() != 2) or (runs[~pool].unique().tolist() != [PROSPECTIVE_RUN]):
        raise ValueError(f"unexpected run layout: {runs.value_counts().to_dict()}")
    log.info(f"{screen.sum()} screen designs, {loop_d4.sum()} loop designs in D4, {(~pool).sum()} prospective")

    # --- rule 1: twins of loop designs; screen clusters
    near_loop = (D[np.ix_(screen, loop_d4)] <= a.tau)
    sidx = idx[screen]
    twin_of_loop = {d: [int(x) for x in idx[loop_d4][near_loop[i]]] for i, d in enumerate(sidx)}
    A = (D[np.ix_(screen, screen)] <= a.tau).astype(int)
    _, lab = connected_components(A, directed=False)
    cluster = pd.Series(lab, index=sidx)
    members = cluster.groupby(cluster).apply(lambda s: list(s.index))

    # --- bands: 3-NN to D4 pool excluding own cluster (and identical designs)
    pos = {d: i for i, d in enumerate(idx)}
    pool_pos = np.where(pool)[0]
    nn3, neigh = {}, {}
    for d in idx[pool]:
        own = set(members[cluster[d]]) if d in cluster.index else {d}
        cols = [j for j in pool_pos if idx[j] not in own and D[pos[d], j] > 0]
        nn3[d] = knn(D, [pos[d]], cols)[0]
        neigh[d] = set(idx[np.array(cols)[np.argsort(D[pos[d], cols])[:K]]])
    nn3 = pd.Series(nn3)
    nearest_pool = {}
    for d in idx[pool]:
        own = set(members[cluster[d]]) if d in cluster.index else {d}
        cols = [j for j in pool_pos if idx[j] not in own]
        nearest_pool[d] = int(idx[cols[int(np.argmin(D[pos[d], cols]))]])

    # --- loop proximity: does a design added in Loops 2-4 become the nearest training design?
    d1_cols = np.where(screen | loops["D1"].values)[0]
    d4_cols = np.where(screen | loops["D4"].values)[0]
    prox = {}
    for d in sidx:
        own = set(members[cluster[d]])
        c1 = [j for j in d1_cols if idx[j] not in own]
        c4 = [j for j in d4_cols if idx[j] not in own]
        n1_d1, n1_d4 = D[pos[d], c1].min(), D[pos[d], c4].min()
        prox[d] = {"nn1_D1_pre": n1_d1, "nn1_D4_pre": n1_d4, "nn3_D1_pre": knn(D, [pos[d]], c1)[0],
                   "nn3_D4_pre": knn(D, [pos[d]], c4)[0], "loop_proximal_nn1": bool(n1_d4 < n1_d1 - 1e-9)}
        k1, k4 = prox[d]["nn3_D1_pre"], prox[d]["nn3_D4_pre"]
        prox[d]["loop_proximal_nn3"] = bool(k4 < k1 - 1e-9)
        prox[d]["nn3_gain_D1_to_D4"] = k1 - k4
        prox[d]["loop_proximal"] = prox[d][f"loop_proximal_{a.proximal_metric}"]
    prox = pd.DataFrame(prox).T
    q_lo, q_hi = nn3.quantile([a.q_low, a.q_high]).values
    band = pd.cut(nn3, [-np.inf, q_lo, q_hi, np.inf], right=False, labels=["near", "medium", "far"])
    log.info(f"band cut-offs on the D4 pool: near < {q_lo:.3f} <= medium < {q_hi:.3f} <= far")

    # --- rules 2/3: D1 range carriers
    d1_train = screen | loops["D1"].values
    R1 = ranges(P[d1_train])

    def breaks_range(held):
        keep = d1_train.copy()
        keep[[pos[d] for d in held]] = False
        R = ranges(P[keep])
        bad = []
        for p in PARAMS:
            if R1.loc[p, "any_nonzero"] and not R.loc[p, "any_nonzero"]:
                bad.append(f"{p}: loses all non-zero designs")
                continue
            for c in ("min", "max", "min_nonzero"):
                if not (np.isclose(R.loc[p, c], R1.loc[p, c]) or (np.isnan(R.loc[p, c]) and np.isnan(R1.loc[p, c]))):
                    bad.append(f"{p}: {c} {R1.loc[p, c]:g} -> {R.loc[p, c]:g}")
        return bad

    # --- per-design eligibility table
    rows = []
    for d in sidx:
        mem = members[cluster[d]]
        reasons = []
        if any(twin_of_loop[m] for m in mem):
            reasons.append("cluster has loop twin " + ",".join(str(x) for m in mem for x in twin_of_loop[m]))
        rb = breaks_range(mem)
        if rb:
            reasons.append("range: " + "; ".join(rb))
        if len({runs[m] for m in mem}) > 1 and len(mem) > a.max_per_run:
            reasons.append("cluster too large")
        if a.protect_critical_neighbours:
            crit = [m for m in mem if nearest_pool[m] in PAPER_CRITICAL]
            if crit:
                reasons.append("nearest training design is paper-critical "
                               + ",".join(f"{m}->{nearest_pool[m]}" for m in crit))
        rows.append({"design": d, "run": runs[d], "cluster": int(cluster[d]),
                     "cluster_members": " ".join(map(str, mem)), "nn3_D4": nn3[d], "band": band[d],
                     "nearest_D4_pool": nearest_pool[d],
                     **prox.loc[d].to_dict(),
                     "eligible": not reasons, "reason": " | ".join(reasons)})
    elig = pd.DataFrame(rows).set_index("design")
    elig.to_csv(out / "eligibility.csv")
    ct = pd.crosstab(elig["run"], [elig["band"], elig["eligible"]])
    ct.to_csv(out / "eligibility_counts.csv")
    summ = elig.groupby(["band", "eligible"], observed=False).size().unstack(fill_value=0)
    log.info(f"\neligible screen designs per band:\n{summ}")
    log.info(f"\nper run (band, eligible):\n{ct}")
    reason_kind = elig.loc[~elig.eligible, "reason"].str.extract(r"^(cluster has loop twin|range|cluster too large|nearest training design is paper-critical)")[0]
    pc = elig[elig.eligible].groupby("band", observed=False)["loop_proximal"].agg(["sum", "size"])
    log.info(f"\nloop-proximal eligible designs per band (sum of size):\n{pc}")
    log.info(f"\nineligibility reasons (first listed): {reason_kind.value_counts().to_dict()}")

    # --- draw: clusters as units
    ec = elig[elig.eligible].reset_index().groupby("cluster").agg(
        members=("design", list), band=("band", lambda s: s.mode().iloc[0]), runs=("run", list))
    rng = np.random.default_rng(a.seed)
    best, best_key, n_valid = None, None, 0
    by_band = {b: ec.index[ec.band == b].tolist() for b in ["near", "medium", "far"]}
    for b, cl in by_band.items():
        nd = sum(len(ec.loc[c, "members"]) for c in cl)
        log.info(f"band {b}: {len(cl)} eligible clusters ({nd} designs)")
    for _ in range(a.n_draws):
        held, ok = [], True
        for b, cl in by_band.items():
            order = rng.permutation(cl)
            size = (lambda c: 1) if a.count_by_cluster else (lambda c: len(ec.loc[c, "members"]))
            got = []
            for c in order:
                if sum(size(x) for x in got) + size(c) <= a.n_per_band:
                    got.append(c)
                if sum(size(x) for x in got) == a.n_per_band:
                    break
            if sum(size(x) for x in got) < a.n_per_band:
                ok = False
                break
            held += [m for c in got for m in ec.loc[c, "members"]]
        if not ok:
            continue
        rc = Counter(runs[d] for d in held)
        if max(rc.values()) > a.max_per_run or len(rc) < a.min_runs:
            continue
        if sum(bool(prox.loc[d, "loop_proximal"]) for d in held) < a.min_loop_proximal:
            continue
        if a.no_neighbour_holdout and any(neigh[d] & (set(held) - {d}) for d in held):
            continue
        if breaks_range(held):
            continue
        n_valid += 1
        hp = [pos[d] for d in held]
        sub = D[np.ix_(hp, hp)]
        key = (len(rc), sub[np.triu_indices(len(hp), 1)].min())
        if best_key is None or key > best_key:
            best, best_key = sorted(held), key
    log.info(f"{n_valid} valid draws out of {a.n_draws}")
    if a.fixed:
        held = sorted(int(x) for x in a.fixed.split(","))
        checks = {}
        missing = [d for d in held if d not in elig.index]
        checks["screen designs only"] = (not missing, f"not screen: {missing}" if missing else "")
        inel = {d: elig.loc[d, "reason"] for d in held if d in elig.index and not elig.loc[d, "eligible"]}
        checks["eligible (no loop twin, range, cluster size)"] = (not inel, str(inel) if inel else "")
        outside = [m for d in held if d in cluster.index for m in members[cluster[d]] if m not in held]
        checks["near-copy clusters held out whole"] = (not outside, f"cluster members not held out: {outside}"
                                                       if outside else "")
        cl_band = {}
        for d in held:
            if d in cluster.index:
                cl_band.setdefault(int(cluster[d]), str(band[d]))
        bc_ = Counter(cl_band.values())
        checks[f"{a.n_per_band} distinct recipes per band"] = (
            all(bc_.get(b, 0) == a.n_per_band for b in ["near", "medium", "far"]), dict(bc_))
        rc = Counter(runs[d] for d in held)
        checks[f"at most {a.max_per_run} per run, at least {a.min_runs} runs"] = (
            max(rc.values()) <= a.max_per_run and len(rc) >= a.min_runs, dict(rc))
        nb = {d: sorted(neigh[d] & (set(held) - {d})) for d in held if neigh[d] & (set(held) - {d})}
        checks["no held-out design among another's 3 nearest neighbours"] = (not nb, str(nb) if nb else "")
        rb = breaks_range(held)
        checks["factor support and dose ranges intact (D1)"] = (not rb, "; ".join(rb))
        lines = [f"  [{'PASS' if ok else 'FAIL'}] {k}  {info}" for k, (ok, info) in checks.items()]
        log.info("\nrule check for the fixed hold-out " + str(held) + ":\n" + "\n".join(lines))
        pd.DataFrame([{"rule": k, "pass": ok, "detail": str(info)} for k, (ok, info) in checks.items()]).to_csv(
            out / "rule_check.csv", index=False)
        hp = [pos[d] for d in held]
        best = held
        best_key = (len(rc), D[np.ix_(hp, hp)][np.triu_indices(len(hp), 1)].min())
    if best is None:
        json.dump({"args": vars(a), "result": "no valid draw"}, open(out / "run_info.json", "w"), indent=2)
        log.info("no valid draw: relax a rule (see eligibility_counts.csv)")
        return

    # --- rule 6: per-stage distances after removal
    held_set = set(best)
    res = []
    for d in best:
        r = {"design": d, "run": runs[d], "band": band[d], "nn3_D4_pool": nn3[d],
             "loop_proximal": bool(prox.loc[d, "loop_proximal"]),
             "cluster_members": elig.loc[d, "cluster_members"]}
        for st, lm in loops.items():
            train = [j for j in np.where(screen | lm.values)[0] if idx[j] not in held_set]
            r[f"nn1_{st}"] = D[pos[d], train].min()
            r[f"nn3_{st}"] = knn(D, [pos[d]], train)[0]
            r[f"nearest_{st}"] = int(idx[train][np.argmin(D[pos[d], train])])
        r.update({p: P.loc[d, p] for p in PARAMS})
        res.append(r)
    res = pd.DataFrame(res).set_index("design")
    res.to_csv(out / "proposed_holdout.csv")
    show = ["run", "band", "loop_proximal", "nn3_D4_pool", "nn3_D1", "nn3_D4", "nearest_D1", "nearest_D4"]
    log.info(f"\nproposed hold-out ({len(best)} designs, {best_key[0]} runs, min pairwise {best_key[1]:.3f}):\n"
             f"{res[show].round(3).to_string()}")
    nz = res[PARAMS].loc[:, (res[PARAMS] != 0).any()]
    log.info(f"\nrecipes (non-zero columns):\n{nz.to_string()}")

    # --- plot
    sns.set_style("white")
    emb = MDS(n_components=2, dissimilarity="precomputed", random_state=0, n_init=4,
              normalized_stress="auto").fit_transform(D)
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.6))
    ax = axes[0]
    col = np.array(["#d9d9d9"] * len(idx), dtype=object)
    col[loop_d4] = "#0a9396"
    col[~pool] = "#bde0fe"
    elig_set = set(elig.index[elig.eligible])
    for i, d in enumerate(idx):
        if d in elig_set:
            col[i] = "#8d99ae"
    ax.scatter(emb[:, 0], emb[:, 1], c=list(col), s=14, linewidths=0)
    bc = {"near": "#2a9d8f", "medium": "#e9c46a", "far": "#ae2012"}
    for d in best:
        i = pos[d]
        ax.scatter(emb[i, 0], emb[i, 1], s=60, facecolors="none", edgecolors=bc[band[d]], linewidths=1.6)
        ax.annotate(str(d), emb[i], fontsize=6, xytext=(3, 3), textcoords="offset points")
    handles = [plt.Line2D([], [], marker="o", ls="", color=c, label=l) for l, c in
               [("screen, ineligible", "#d9d9d9"), ("screen, eligible", "#8d99ae"), ("loop (D1-D4)", "#0a9396"),
                ("LPHO015", "#bde0fe")]] + \
              [plt.Line2D([], [], marker="o", ls="", mfc="none", mec=c, label=f"held out: {b}") for b, c in bc.items()]
    ax.legend(handles=handles, fontsize=7, frameon=False, loc="best")
    ax.set_xticks([]); ax.set_yticks([])
    ax.set_title("Design space (log_max, MDS)", fontsize=9)
    sns.despine(ax=ax, left=True, bottom=True)
    ax = axes[1]
    v = nn3.values
    ax.hist(v, bins=30, color="#d9d9d9")
    ax.hist(elig.loc[elig.eligible, "nn3_D4"], bins=np.histogram_bin_edges(v, 30), color="#8d99ae")
    for c in (q_lo, q_hi):
        ax.axvline(c, color="k", ls="--", lw=0.8)
    for d in best:
        ax.axvline(nn3[d], color=bc[band[d]], lw=1.2, alpha=0.8)
    ax.set_xlabel("mean 3-NN distance to D4 pool")
    ax.set_ylabel("designs")
    ax.set_title("Pool (grey), eligible (blue-grey), held out (lines)", fontsize=9)
    sns.despine(ax=ax)
    fig.tight_layout()
    for ext in ("png", "svg"):
        fig.savefig(out / f"proposed_holdout.{ext}", dpi=300, bbox_inches="tight")

    json.dump({"args": vars(a), "cutoffs": {"q_low": float(q_lo), "q_high": float(q_hi)},
               "n_valid_draws": n_valid, "held_out": [int(d) for d in best],
               "n_runs": int(best_key[0]), "min_pairwise_distance": float(best_key[1]),
               "stages": STAGES, "screen_runs": SCREEN_RUNS},
              open(out / "run_info.json", "w"), indent=2)
    log.info(f"done -> {out}")


if __name__ == "__main__":
    main()
