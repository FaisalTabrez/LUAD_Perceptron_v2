"""
phase1_feature_selection/preprocess.py
=======================================
TCGA-LUAD miRNA data loading, label derivation, and quality filtering.

Consolidates the logic previously spread across:
  - find_signi_mirna.py
  - clinical-mirna-merge.py

Usage
-----
    from phase1_feature_selection.preprocess import load_tcga_mirna
    X, y, feature_names = load_tcga_mirna("data/TCGA-LUAD.mirna.tsv")
"""

import numpy as np
import pandas as pd
from pathlib import Path
from config import RANDOM_SEED


def _derive_label(barcode: str) -> float:
    """
    Parse a TCGA barcode to derive a binary label.

    TCGA barcode structure: TCGA-XX-XXXX-{sample_code}
    Sample codes starting with '0' → primary tumor  (label = 1)
    Sample codes starting with '1' → solid normal tissue (label = 0)
    All others → NaN (excluded)
    """
    try:
        sample_code = str(barcode).split("-")[3]
        if sample_code.startswith("0"):
            return 1.0   # Cancer
        elif sample_code.startswith("1"):
            return 0.0   # Healthy
        return np.nan
    except (IndexError, AttributeError):
        return np.nan


def load_tcga_mirna(
    mirna_path: str | Path,
    min_mean_expression: float = 1.0,
    verbose: bool = True,
) -> tuple[pd.DataFrame, pd.Series, list[str]]:
    """
    Load and preprocess the TCGA-LUAD miRNA expression matrix.

    Parameters
    ----------
    mirna_path : str | Path
        Path to the TCGA miRNA TSV (genes × samples).
    min_mean_expression : float
        Minimum mean read count across all samples required to keep a miRNA.
        Removes near-zero-variance noise features (default 1.0).
    verbose : bool
        Print dataset statistics.

    Returns
    -------
    X : pd.DataFrame  — shape (n_samples, n_miRNAs)
    y : pd.Series     — binary labels {1: cancer, 0: healthy}
    feature_names : list[str]
    """
    df = pd.read_csv(mirna_path, sep="\t", index_col=0)
    df = df.T  # transpose to samples × features

    # Derive labels
    df["Target"] = [_derive_label(idx) for idx in df.index]
    df = df.dropna(subset=["Target"])
    df["Target"] = df["Target"].astype(int)

    # Abundance pre-filter
    mirna_cols = df.columns.drop("Target")
    mean_expr = df[mirna_cols].mean()
    abundant = mean_expr[mean_expr >= min_mean_expression].index
    df = df[abundant.tolist() + ["Target"]]

    X = df.drop(columns=["Target"])
    y = df["Target"]

    if verbose:
        n_cancer  = int(y.sum())
        n_healthy = int((y == 0).sum())
        print(f"[Preprocess] Loaded {X.shape[0]} samples × {X.shape[1]} miRNAs")
        print(f"             Cancer: {n_cancer} | Healthy: {n_healthy} "
              f"(imbalance ratio {n_cancer/n_healthy:.1f}:1)")

    return X, y, X.columns.tolist()
