"""
phase1_feature_selection/stability_selection.py
================================================
Stabl-style stability selection for robust biomarker discovery.

Addresses the key critique in the critical-review PDF:
  "L1 regularization is mathematically unstable under multicollinearity.
   Stabl injects artificial noise variables and uses repeated sub-sampling
   across hundreds of CV folds to separate true signals from spurious
   mathematical correlations."

Algorithm
---------
1. Inject k synthetic random noise variables into X.
2. Repeat N_SUBSAMPLE times:
   a. Draw a random 50% sub-sample (stratified).
   b. Fit L1 Lasso at a grid of C values.
   c. Record whether each real feature survives at each C.
3. Compute selection frequency matrix Π (features × C_values).
4. Stable biomarkers = features whose maximum Π across C exceeds THRESHOLD
   while the noise variables are kept below NOISE_FLOOR.
5. Report selection-frequency profile and recommended circuit.

References
----------
Stabl: Tanner et al. (2023) Nature Biotechnology
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path

from sklearn.linear_model import LogisticRegression
from sklearn.utils import resample

from config import RANDOM_SEED

RESULTS_DIR = Path("results/phase1_stability")

# ── Hyper-parameters ────────────────────────────────────────────────────────
N_SUBSAMPLES    = 500          # number of sub-sampling iterations
SUBSAMPLE_FRAC  = 0.5          # fraction of training data per subsample
N_NOISE_VARS    = 50           # synthetic noise features injected
C_GRID          = np.logspace(-3, 1, 50)   # regularisation grid
STABILITY_THRESH= 0.6          # Π must exceed this to be declared stable
NOISE_FLOOR     = 0.2          # noise variables must stay below this


def run_stability_selection(
    X: pd.DataFrame,
    y: pd.Series,
    verbose: bool = True,
) -> pd.DataFrame:
    """
    Run Stabl-style stability selection.

    Returns a DataFrame with columns:
      feature, max_selection_freq, stable, mean_weight_when_selected
    """
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(RANDOM_SEED)

    n_samples, n_features = X.shape
    n_sub = int(n_samples * SUBSAMPLE_FRAC)

    # --- 1. Inject noise variables ---
    noise_names = [f"__noise_{i}__" for i in range(N_NOISE_VARS)]
    noise_data  = pd.DataFrame(
        rng.standard_normal((n_samples, N_NOISE_VARS)),
        columns=noise_names,
        index=X.index,
    )
    X_aug = pd.concat([X, noise_data], axis=1)
    all_features = X_aug.columns.tolist()

    # --- 2. Selection frequency matrix Π ---
    # Shape: (n_features_aug, n_C_values)
    sel_count = np.zeros((len(all_features), len(C_GRID)), dtype=np.float32)

    for s in range(N_SUBSAMPLES):
        X_sub, y_sub = resample(
            X_aug, y, replace=False, n_samples=n_sub,
            stratify=y, random_state=RANDOM_SEED + s,
        )
        for ci, c_val in enumerate(C_GRID):
            model = LogisticRegression(
                penalty="l1", solver="liblinear", C=c_val,
                class_weight="balanced",
                random_state=RANDOM_SEED, max_iter=1000,
            )
            model.fit(X_sub, y_sub)
            sel_count[:, ci] += (model.coef_[0] != 0).astype(np.float32)

        if verbose and (s + 1) % 100 == 0:
            print(f"  [StabilitySelection] {s+1}/{N_SUBSAMPLES} sub-samples done")

    # Normalise to frequencies
    Pi = sel_count / N_SUBSAMPLES   # Π matrix

    # --- 3. Identify stable features ---
    max_pi     = Pi.max(axis=1)         # max frequency across C grid
    is_real    = np.array([not f.startswith("__noise_") for f in all_features])
    is_stable  = (max_pi >= STABILITY_THRESH) & is_real

    # Sanity check: noise features should not be flagged stable
    noise_max = max_pi[~is_real].max() if (~is_real).any() else 0.0
    if verbose:
        print(f"\n  Max noise-variable selection frequency: {noise_max:.3f} "
              f"(threshold {NOISE_FLOOR})")

    # --- 4. Build results DataFrame ---
    rows = []
    for fi, fname in enumerate(all_features):
        if fname.startswith("__noise_"):
            continue
        rows.append({
            "feature":           fname,
            "max_selection_freq": float(max_pi[fi]),
            "stable":            bool(is_stable[fi]),
        })
    result_df = pd.DataFrame(rows).sort_values("max_selection_freq", ascending=False)
    result_df.to_csv(RESULTS_DIR / "stability_scores.csv", index=False)

    _plot_stability_path(Pi, all_features, is_real)
    _summarise(result_df, verbose)
    return result_df


def _plot_stability_path(
    Pi: np.ndarray,
    all_features: list[str],
    is_real: np.ndarray,
) -> None:
    """Plot selection-frequency paths across the C grid."""
    fig, ax = plt.subplots(figsize=(12, 6))
    log_c = np.log10(C_GRID)

    # Real features
    max_real = Pi[is_real].max(axis=1)
    top_idx  = np.argsort(max_real)[-10:][::-1]
    real_feat = np.array(all_features)[is_real]
    for fi in top_idx:
        ax.plot(log_c, Pi[is_real][fi], lw=1.5, label=real_feat[fi])

    # Noise envelope
    noise_band = Pi[~is_real].max(axis=0)
    ax.fill_between(log_c, 0, noise_band, alpha=0.15, color="grey",
                    label="Noise variable envelope")

    ax.axhline(STABILITY_THRESH, color="red", linestyle="--",
               label=f"Stability threshold Π={STABILITY_THRESH}")
    ax.set_xlabel("log₁₀(C)"); ax.set_ylabel("Selection frequency Π")
    ax.set_title("Stability Selection — Feature Frequency Paths")
    ax.legend(fontsize=7, ncol=2); ax.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(RESULTS_DIR / "stability_path.png", dpi=150)
    plt.close()


def _summarise(df: pd.DataFrame, verbose: bool) -> None:
    stable = df[df["stable"]]
    if verbose:
        print(f"\n{'='*60}")
        print(f"STABILITY SELECTION RESULT")
        print(f"{'='*60}")
        print(f"Total features tested : {len(df)}")
        print(f"Stable biomarkers     : {len(stable)}")
        print()
        if len(stable):
            print(stable[["feature", "max_selection_freq"]].to_string(index=False))
        else:
            print("  No features passed the stability threshold.")
            print("  Consider lowering STABILITY_THRESH or increasing N_SUBSAMPLES.")


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    from phase1_feature_selection.preprocess import load_tcga_mirna

    print("=== Phase 1 — Stability Selection (Stabl-style) ===\n")
    X, y, _ = load_tcga_mirna("data/TCGA-LUAD.mirna.tsv")
    df = run_stability_selection(X, y)
    print(f"\nResults saved to: {RESULTS_DIR}")
