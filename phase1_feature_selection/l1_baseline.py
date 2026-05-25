"""
phase1_feature_selection/l1_baseline.py
========================================
L1-regularized (Lasso) logistic regression for sparse miRNA biomarker discovery.

Refactored from the original L1_ML.py.  Provides the baseline circuit that
Phase 1 stability_selection.py then validates rigorously.

Key outputs
-----------
- Stratified 5-fold cross-validation (ROC-AUC, sensitivity, specificity, F1)
- Bootstrap weight distributions (1 000 resamplings)
- Cross-validated ROC curve saved to results/phase1/
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
from datetime import datetime

from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import (
    roc_auc_score, roc_curve, auc,
    recall_score, f1_score, accuracy_score,
    confusion_matrix,
)
from sklearn.dummy import DummyClassifier

from config import RANDOM_SEED

RESULTS_DIR = Path("results/phase1_l1_baseline")


def find_sparse_circuit(
    X: pd.DataFrame,
    y: pd.Series,
    min_features: int = 2,
    max_features: int = 5,
) -> tuple:
    """
    Search over C values to find the L1 model yielding a sparse circuit
    with [min_features, max_features] non-zero coefficients.

    Returns (fitted_model, feature_names, weights, bias) or
            (None, [], [], 0) if no stable circuit found.
    """
    for c_val in np.logspace(-3, 1, 300):
        model = LogisticRegression(
            penalty="l1", solver="liblinear", C=c_val,
            class_weight="balanced",
            random_state=RANDOM_SEED, max_iter=2000,
        )
        model.fit(X, y)
        coefs = model.coef_[0]
        n_nonzero = np.sum(coefs != 0)
        if min_features <= n_nonzero <= max_features:
            idx = np.where(coefs != 0)[0]
            return model, X.columns[idx].tolist(), coefs[idx], model.intercept_[0]
    return None, [], [], 0.0


def run_cross_validation(
    X: pd.DataFrame,
    y: pd.Series,
    n_splits: int = 5,
) -> pd.DataFrame:
    """
    Stratified K-fold cross-validation.  Returns a DataFrame of per-fold metrics.
    """
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=RANDOM_SEED)

    records = []
    y_all, y_prob_all = [], []

    for fold, (tr_idx, te_idx) in enumerate(skf.split(X, y), 1):
        X_tr, X_te = X.iloc[tr_idx], X.iloc[te_idx]
        y_tr, y_te = y.iloc[tr_idx], y.iloc[te_idx]

        model, features, weights, bias = find_sparse_circuit(X_tr, y_tr)
        if model is None:
            print(f"  [Fold {fold}] WARNING: no stable sparse circuit found.")
            continue

        y_pred = model.predict(X_te)
        y_prob = model.predict_proba(X_te)[:, 1]
        tn, fp, fn, tp = confusion_matrix(y_te, y_pred).ravel()

        records.append({
            "fold": fold,
            "roc_auc":     roc_auc_score(y_te, y_prob),
            "sensitivity": recall_score(y_te, y_pred, pos_label=1),
            "specificity": recall_score(y_te, y_pred, pos_label=0),
            "f1":          f1_score(y_te, y_pred, pos_label=1),
            "accuracy":    accuracy_score(y_te, y_pred),
            "tp": int(tp), "tn": int(tn), "fp": int(fp), "fn": int(fn),
            "circuit":     features,
            "weights":     weights.tolist(),
            "bias":        bias,
        })
        y_all.extend(y_te); y_prob_all.extend(y_prob)
        print(f"  [Fold {fold}] AUC={records[-1]['roc_auc']:.4f} "
              f"Sens={records[-1]['sensitivity']:.4f} "
              f"Spec={records[-1]['specificity']:.4f} "
              f"Circuit: {features}")

    df = pd.DataFrame(records)
    _plot_roc(np.array(y_all), np.array(y_prob_all))
    _plot_confusion(df)
    df.to_csv(RESULTS_DIR / "cv_metrics.csv", index=False)
    return df


def run_bootstrap_stability(
    X: pd.DataFrame,
    y: pd.Series,
    n_bootstrap: int = 1000,
) -> pd.DataFrame:
    """
    Bootstrap weight stability analysis.
    Estimates the selection frequency of each miRNA across resampled datasets.
    This is a simplified Stabl-style analysis; see stability_selection.py for
    the full noise-injection version.
    """
    rng = np.random.default_rng(RANDOM_SEED)
    freq = {m: 0 for m in X.columns}
    weight_dist: dict[str, list[float]] = {m: [] for m in X.columns}

    for i in range(n_bootstrap):
        idx = rng.choice(len(X), size=len(X), replace=True)
        _, features, weights, _ = find_sparse_circuit(X.iloc[idx], y.iloc[idx])
        for f, w in zip(features, weights):
            freq[f] += 1
            weight_dist[f].append(w)
        if (i + 1) % 200 == 0:
            print(f"  Bootstrap {i+1}/{n_bootstrap}")

    rows = []
    for m in X.columns:
        pct = freq[m] / n_bootstrap * 100
        wts = weight_dist[m]
        rows.append({
            "miRNA": m,
            "selection_frequency": freq[m],
            "selection_pct": round(pct, 2),
            "mean_weight": np.nanmean(wts) if wts else 0.0,
            "std_weight":  np.nanstd(wts)  if wts else 0.0,
        })
    df = pd.DataFrame(rows).sort_values("selection_pct", ascending=False)
    df.to_csv(RESULTS_DIR / "bootstrap_stability.csv", index=False)

    # Violin plot for top features
    top = df[df["selection_pct"] >= 5.0]["miRNA"].tolist()[:8]
    if top:
        data = [weight_dist[m] for m in top]
        fig, ax = plt.subplots(figsize=(12, 5))
        ax.violinplot(data, showmeans=True, showmedians=True)
        ax.set_xticks(range(1, len(top) + 1))
        ax.set_xticklabels(top, rotation=45, ha="right")
        ax.axhline(0, color="red", linestyle="--", alpha=0.5)
        ax.set_title("Bootstrap Weight Stability (1 000 resamplings)")
        ax.set_ylabel("L1 Coefficient")
        plt.tight_layout()
        plt.savefig(RESULTS_DIR / "bootstrap_violin.png", dpi=150)
        plt.close()
    return df


# ---------------------------------------------------------------------------
# Internal plot helpers
# ---------------------------------------------------------------------------

def _plot_roc(y_true: np.ndarray, y_prob: np.ndarray) -> None:
    fpr, tpr, _ = roc_curve(y_true, y_prob)
    roc_auc = auc(fpr, tpr)
    fig, ax = plt.subplots(figsize=(7, 6))
    ax.plot(fpr, tpr, lw=2, color="darkorange", label=f"AUC = {roc_auc:.3f}")
    ax.plot([0, 1], [0, 1], "k--", lw=1)
    ax.set_xlabel("False Positive Rate"); ax.set_ylabel("True Positive Rate")
    ax.set_title("Cross-Validated ROC — L1 Lasso")
    ax.legend(loc="lower right"); ax.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(RESULTS_DIR / "roc_curve.png", dpi=150); plt.close()


def _plot_confusion(df: pd.DataFrame) -> None:
    tp = df["tp"].sum(); tn = df["tn"].sum()
    fp = df["fp"].sum(); fn = df["fn"].sum()
    cm = np.array([[tn, fp], [fn, tp]])
    fig, ax = plt.subplots(figsize=(6, 5))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
                xticklabels=["Pred Healthy", "Pred Cancer"],
                yticklabels=["True Healthy", "True Cancer"], ax=ax)
    ax.set_title(f"Aggregate Confusion Matrix — 5-Fold CV\n"
                 f"Sensitivity={tp/(tp+fn):.3f}  Specificity={tn/(tn+fp):.3f}")
    plt.tight_layout()
    plt.savefig(RESULTS_DIR / "confusion_matrix.png", dpi=150); plt.close()


# ---------------------------------------------------------------------------
# CLI entry-point
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    from phase1_feature_selection.preprocess import load_tcga_mirna

    print("=== Phase 1 — L1 Lasso Baseline ===")
    X, y, _ = load_tcga_mirna("data/TCGA-LUAD.mirna.tsv")

    print("\n[1] Cross-validation …")
    cv_df = run_cross_validation(X, y)
    print(cv_df[["fold", "roc_auc", "sensitivity", "specificity", "f1"]].to_string(index=False))

    print("\n[2] Bootstrap stability …")
    stab_df = run_bootstrap_stability(X, y)
    print(stab_df.head(10).to_string(index=False))
    print(f"\nResults saved to: {RESULTS_DIR}")
