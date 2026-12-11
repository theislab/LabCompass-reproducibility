"""Marker dotplot for all annotated cell types (referee comment on Fig. 2F).

Fig. 2F was made in data_notebooks/loop0/data_analysis/general_analyisis_fig_2.ipynb (cell 8) from
loop1_annotated_500k.h5ad, restricted to a hand-picked list of 14 of the 24 annotated cell types. The referee asks
whether the missing types were absent from the training data or not identifiable with the panel. This redraws the
same plot (same file, same markers in the same order, same scanpy settings) for all 24 types, in the category order
of the annotation (= Fig. 2D legend order), with the display names used in Fig. 2D.

Outputs (in --out-dir):
  marker_dotplot_all_celltypes.{svg,pdf,png}   the plot, colour scale set by the data (as in Fig. 2F)
  marker_dotplot_all_celltypes_scaled.{...}    same, each marker min-max scaled across cell types
  marker_dotplot_all_celltypes_mean.csv        mean marker value per cell type (the dot colour)
  marker_dotplot_all_celltypes_fraction.csv    fraction of cells with a value > 0 per cell type (the dot size)
  cell_counts.csv                              number of cells per cell type
Reads the h5ad read-only.
"""

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import numpy as np
import pandas as pd
import scanpy as sc

# display names as in the Fig. 2D legend
DISPLAY = {"earlyMPP": "EarlyMPP", "GMP_cycling": "GMP-cycling", "MPP_MgkEry": "MPP-MgkEry",
           "MgKEryPro1": "MgkEryPro1", "MgKEryPro2": "MgkEryPro2", "preProB": "Pre-ProB",
           "Early_GMP": "EarlyGMP",
           # renamed in the Fig. 2 notebook (rename_map) before plotting
           "late_MgkPro": "MgkPro", "pre_cDC1": "Pre-DC1", "pre_cDC2": "Pre-DC2"}
FIG2F_TYPES = ["HSCs", "MPP", "late_MgkPro", "EosBasMast1", "EryPro", "MLP", "preProB", "ProB", "pre_cDC1", "pre_cDC2",
               "CD14Mono", "CD16Mono", "CyclingPro1", "CyclingPro2"]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--adata", required=True)
    ap.add_argument("--out-dir", required=True)
    args = ap.parse_args()
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)

    adata = sc.read_h5ad(args.adata)
    ct = adata.obs["cell_type"]
    print(f"{adata.n_obs} cells, {adata.n_vars} markers, {ct.cat.categories.size} cell types")
    missing = [c for c in FIG2F_TYPES if c not in ct.cat.categories]
    assert not missing, f"Fig. 2F types not found in the annotation: {missing}"

    adata.obs["cell_type_display"] = pd.Categorical(
        [DISPLAY.get(c, c) for c in ct], categories=[DISPLAY.get(c, c) for c in ct.cat.categories], ordered=True)
    markers = adata.var_names.tolist()

    X = adata.X.toarray() if hasattr(adata.X, "toarray") else np.asarray(adata.X)
    df = pd.DataFrame(X, columns=markers)
    df["cell_type"] = adata.obs["cell_type_display"].values
    g = df.groupby("cell_type", observed=False)
    g[markers].mean().to_csv(out / "marker_dotplot_all_celltypes_mean.csv")
    g[markers].agg(lambda s: (s > 0).mean()).to_csv(out / "marker_dotplot_all_celltypes_fraction.csv")
    counts = g.size().rename("n_cells").to_frame()
    counts["in_fig2F"] = [c in {DISPLAY.get(t, t) for t in FIG2F_TYPES} for c in counts.index]
    counts.to_csv(out / "cell_counts.csv")
    print(counts.to_string())

    # raw means (as in Fig. 2F) and each marker min-max scaled across cell types (standard_scale="var")
    for suffix, scale in (("", None), ("_scaled", "var")):
        dp = sc.pl.dotplot(adata, var_names=markers, groupby="cell_type_display", figsize=(7, 5.5), dot_max=1,
                           cmap="magma", standard_scale=scale, show=False, return_fig=True)
        if scale:
            dp.legend(colorbar_title="Mean expression\nscaled per marker")
        dp.make_figure()
        for ext in ("svg", "pdf", "png"):
            dp.fig.savefig(out / f"marker_dotplot_all_celltypes{suffix}.{ext}", bbox_inches="tight", dpi=300)
    print("written to", out)


if __name__ == "__main__":
    main()
