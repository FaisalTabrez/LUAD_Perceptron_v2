"""
phase3_scrnaseq_gate_search/sc_preprocessing.py
================================================
Single-cell RNA-seq data loading, annotation inspection, and binary
label construction for the logic-gate search.

Consolidates:
  - sc_check.py
  - sc_train.py

Usage
-----
    from phase3_scrnaseq_gate_search.sc_preprocessing import load_sc_data
    adata, labels = load_sc_data("data/LUAD.h5ad")
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from pathlib import Path

try:
    import anndata as ad
    import scanpy as sc
    SCANPY_AVAILABLE = True
except ImportError:
    SCANPY_AVAILABLE = False
    print("[sc_preprocessing] WARNING: scanpy/anndata not installed. "
          "Install with: pip install scanpy anndata")

# ── Cell-type taxonomy (from sc_check.py inspections) ──────────────────────
# Level-1 broad labels present in LUAD.h5ad
CANCER_LEVEL1_LABELS = {
    # Explicit oncology labels
    "malignant", "tumor", "cancer", "luad", "adenocarcinoma",
    "malignant epithelial", "epithelial cancer",
    # Broad epithelial — used in this dataset; refined by level-2 if needed
    "epithelial",
}

IMMUNE_LABELS = {
    "t cell", "b cell", "nk cell", "myeloid", "dendritic",
    "macrophage", "monocyte", "neutrophil", "mast cell",
    "plasmablast", "plasma cell",
}

# ── AnnData obs columns to probe (from sc_check.py) ────────────────────────
CANDIDATE_CELL_TYPE_COLS = [
    "author_cell_type_level_1",
    "author_cell_type_level_2",
    "cell_type",
    "celltype",
    "leiden",
    "disease",
]


def load_sc_data(
    h5ad_path: str | Path,
    cell_type_col: str | None = None,
    verbose: bool = True,
) -> tuple:
    """
    Load the single-cell AnnData object and construct a binary label Series.

    Parameters
    ----------
    h5ad_path : path to .h5ad file
    cell_type_col : obs column to use for labelling.
                    If None, auto-detected from CANDIDATE_CELL_TYPE_COLS.
    verbose : print inspection summary

    Returns
    -------
    adata : AnnData object with .obs['is_cancer'] column added
    labels : pd.Series of {1: cancer, 0: not-cancer}
    """
    if not SCANPY_AVAILABLE:
        raise ImportError("scanpy and anndata are required for this module.")

    adata = sc.read_h5ad(h5ad_path)

    if verbose:
        print(f"[sc_preprocessing] Loaded AnnData: {adata.shape[0]:,} cells × "
              f"{adata.shape[1]:,} genes")
        print(f"  .obs columns: {list(adata.obs.columns)}")

    # Auto-detect cell-type column
    if cell_type_col is None:
        for col in CANDIDATE_CELL_TYPE_COLS:
            if col in adata.obs.columns:
                cell_type_col = col
                break
        if cell_type_col is None:
            raise ValueError(
                f"Could not auto-detect a cell-type column from {CANDIDATE_CELL_TYPE_COLS}. "
                "Please pass cell_type_col explicitly."
            )
        if verbose:
            print(f"  Auto-selected cell-type column: '{cell_type_col}'")

    # Print unique cell types
    unique_types = adata.obs[cell_type_col].dropna().unique()
    if verbose:
        print(f"\n  Unique cell types in '{cell_type_col}' ({len(unique_types)} total):")
        for ct in sorted(unique_types):
            count = (adata.obs[cell_type_col] == ct).sum()
            print(f"    {ct:40s} — {count:5,} cells")

    # Build binary label — handle both plain string and Categorical obs columns
    raw_col = adata.obs[cell_type_col]
    if hasattr(raw_col, "cat"):
        # Categorical series: add "unknown" category before filling
        if "unknown" not in raw_col.cat.categories:
            raw_col = raw_col.cat.add_categories("unknown")
        raw_col = raw_col.fillna("unknown")
    else:
        raw_col = raw_col.fillna("unknown")
    labels_raw = raw_col.astype(str).str.lower()
    is_cancer = labels_raw.apply(
        lambda ct: any(label in ct for label in CANCER_LEVEL1_LABELS)
    ).astype(int)

    adata.obs["is_cancer"] = is_cancer

    if verbose:
        n_cancer = int(is_cancer.sum())
        n_other  = int((is_cancer == 0).sum())
        print(f"\n  Binary labels assigned:")
        print(f"    Cancer (1): {n_cancer:,} cells")
        print(f"    Other  (0): {n_other:,} cells")
        if n_cancer == 0:
            print("\n  ⚠ WARNING: Zero cancer cells detected with current labels.")
            print("    Adjust CANCER_LEVEL1_LABELS in sc_preprocessing.py or "
                  "pass cell_type_col explicitly.")

    return adata, is_cancer


def get_expression_matrix(
    adata,
    layer: str | None = None,
    use_raw: bool = False,
) -> pd.DataFrame:
    """
    Extract a (cells × genes) expression DataFrame from AnnData.

    Parameters
    ----------
    layer : specific layer name (e.g. 'counts', 'normalized')
    use_raw : use adata.raw if True
    """
    import scipy.sparse

    if use_raw and adata.raw is not None:
        X = adata.raw.X
        var = adata.raw.var
    elif layer and layer in adata.layers:
        X = adata.layers[layer]
        var = adata.var
    else:
        X = adata.X
        var = adata.var

    if scipy.sparse.issparse(X):
        X = X.toarray()

    df = pd.DataFrame(X, index=adata.obs_names, columns=var.index)

    # Map Ensembl IDs to gene symbols if available
    if "gene_symbols" in var.columns:
        df.columns = var["gene_symbols"].values
    elif "gene_name" in var.columns:
        df.columns = var["gene_name"].values

    return df
