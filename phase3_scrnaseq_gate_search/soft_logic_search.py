"""
phase3_scrnaseq_gate_search/soft_logic_search.py
=================================================
Continuous ("soft") logic gate search using sigmoidal Hill transfer functions.

WHY THIS MODULE EXISTS
----------------------
The PDF critique identifies a key flaw in the Boolean search:

  "A healthy cell expressing EPCAM just marginally below the strict 95th
   percentile threshold evaluates as a safe '0' in the discrete Boolean model,
   but in a physical biological circuit this level would still generate a
   significant, potentially lethal leak of Caspase-9."

This module replaces the hard Boolean step function with continuous
sigmoidal Hill functions that mirror actual biochemical behaviour:

  h(x; K, n) = x^n / (K^n + x^n)

The reward is computed on the predicted steady-state Caspase-9 output P_ss
for each individual cell, not on a binary classification array.

Gate topology (OR-AND, matching Phase 3 Boolean search):
  P_ss ∝ [1 - (1-h_P1)(1-h_P2)] · (1 - h_R)  · α_max / γ

Cells with P_ss ≥ LETHAL_THRESHOLD are considered killed.

Reward:
  Σ(killed cancer) · REWARD_KILL - Σ(killed healthy) · PENALTY_FP
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path

from config import (
    SOFT_HILL_N, LETHAL_THRESHOLD,
    ALPHA_MAX, GAMMA_DEGRADATION,
    ELITE_OVER_POOL, ELITE_UNDER_POOL,
    RANDOM_SEED,
)

RESULTS_DIR = Path("results/phase3_soft_logic")

REWARD_KILL_TP = 1.0
PENALTY_FP     = 5.0


def _hill(x: np.ndarray, K: float, n: float) -> np.ndarray:
    """Vectorised Hill function."""
    return x**n / (K**n + x**n)


def _or_and_output(
    p1_expr: np.ndarray,
    p2_expr: np.ndarray,
    rep_expr: np.ndarray,
    K_p: float,
    K_r: float,
    n: float = SOFT_HILL_N,
) -> np.ndarray:
    """
    Continuous (soft) OR-AND gate output in [0, 1].
    Maps to steady-state Caspase-9 concentration when multiplied by α_max/γ.
    """
    h_p1  = _hill(p1_expr,  K_p, n)
    h_p2  = _hill(p2_expr,  K_p, n)
    h_rep = _hill(rep_expr, K_r, n)

    # Soft OR: 1 - (1-h_p1)(1-h_p2)
    soft_or  = 1.0 - (1.0 - h_p1) * (1.0 - h_p2)
    # Repressor inverts: (1 - h_rep)
    soft_and = soft_or * (1.0 - h_rep)
    return soft_and


def _compute_K_from_percentile(expr_col: np.ndarray, pct: float = 50) -> float:
    """Set K to the given percentile of the expression distribution."""
    return float(np.percentile(expr_col[expr_col > 0], pct)) if (expr_col > 0).any() else 1.0


def run_soft_logic_search(
    expr: pd.DataFrame,
    labels: pd.Series,
    over_pool: list[str],
    under_pool: list[str],
    max_combos: int = 200_000,
) -> pd.DataFrame:
    """
    Evaluate up to max_combos gate combinations using continuous Hill logic.

    Parameters
    ----------
    expr      : (cells × genes) expression DataFrame
    labels    : binary {1: cancer, 0: other}
    over_pool : promoter candidate genes (from boolean_exhaustive.py DE pools)
    under_pool: repressor candidate genes
    max_combos: cap on combinations evaluated (reduce for fast runs)

    Returns
    -------
    ranked DataFrame of gate configurations by soft-logic reward
    """
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    labels_arr = labels.values.astype(np.float32)
    n_cancer   = int(labels_arr.sum())
    n_other    = int((labels_arr == 0).sum())
    P_max      = ALPHA_MAX / GAMMA_DEGRADATION   # theoretical max Caspase-9 (nM)

    # Pre-cache expression arrays and K values
    cache = {}
    for g in set(over_pool + under_pool):
        if g in expr.columns:
            v = expr[g].values.astype(np.float32)
            K = _compute_K_from_percentile(v, pct=50)
            cache[g] = (v, K)

    records = []
    evaluated = 0

    import random
    rng = random.Random(RANDOM_SEED)
    # Sample from the full combination space
    combos = []
    p_list = [g for g in over_pool  if g in cache]
    r_list = [g for g in under_pool if g in cache]

    for p1 in p_list:
        for p2 in p_list:
            if p2 <= p1:
                continue   # canonical ordering avoids duplicates
            for rep in r_list:
                combos.append((p1, p2, rep))
                if len(combos) >= max_combos * 2:
                    break
            if len(combos) >= max_combos * 2:
                break
        if len(combos) >= max_combos * 2:
            break

    if len(combos) > max_combos:
        rng.shuffle(combos)
        combos = combos[:max_combos]

    print(f"[SoftLogic] Evaluating {len(combos):,} gate combinations …")

    for p1, p2, rep in combos:
        p1_arr,  K_p1  = cache[p1]
        p2_arr,  K_p2  = cache[p2]
        rep_arr, K_rep = cache[rep]

        # Use mean K for promoters
        K_p = (K_p1 + K_p2) / 2

        gate_out = _or_and_output(p1_arr, p2_arr, rep_arr, K_p, K_rep)
        P_ss     = gate_out * P_max   # steady-state Caspase-9 (nM)

        fired = (P_ss >= LETHAL_THRESHOLD).astype(np.float32)

        tp = float(np.dot(fired, labels_arr))
        fp = float(fired.sum()) - tp
        tn = n_other  - fp
        fn = n_cancer - tp

        reward = REWARD_KILL_TP * tp - PENALTY_FP * fp

        records.append({
            "promoter1":     p1,
            "promoter2":     p2,
            "repressor":     rep,
            "tp": int(tp), "tn": int(tn), "fp": int(fp), "fn": int(fn),
            "sensitivity":   round(tp / n_cancer * 100, 2) if n_cancer > 0 else 0.0,
            "fp_rate":       round(fp / n_other  * 100, 4) if n_other  > 0 else 0.0,
            "reward":        round(reward, 2),
            "mean_P_cancer": round(float(P_ss[labels_arr == 1].mean()), 2),
            "mean_P_healthy":round(float(P_ss[labels_arr == 0].mean()), 2),
        })
        evaluated += 1

    df = pd.DataFrame(records).sort_values("reward", ascending=False).reset_index(drop=True)
    df.to_csv(RESULTS_DIR / "soft_logic_gate_results.csv", index=False)

    _print_top(df)
    _plot_caspase_distributions(df.iloc[0], expr, labels, cache)
    return df


def _print_top(df: pd.DataFrame, n: int = 5) -> None:
    print(f"\n{'='*70}")
    print(f"TOP {n} SOFT-LOGIC GATE CONFIGURATIONS")
    print(f"{'='*70}")
    print(df.head(n)[
        ["promoter1", "promoter2", "repressor",
         "sensitivity", "fp_rate", "reward",
         "mean_P_cancer", "mean_P_healthy"]
    ].to_string(index=True))
    best = df.iloc[0]
    print(f"\n  OPTIMAL: ({best.promoter1} OR {best.promoter2}) AND NOT {best.repressor}")
    print(f"  Kill rate   : {best.sensitivity:.2f}%")
    print(f"  FP rate     : {best.fp_rate:.4f}%")
    print(f"  Mean Casp-9 cancer  : {best.mean_P_cancer:.1f} nM")
    print(f"  Mean Casp-9 healthy : {best.mean_P_healthy:.1f} nM")


def _plot_caspase_distributions(best_row, expr, labels, cache) -> None:
    """
    Plot the predicted Caspase-9 distribution for the best gate
    across cancer vs. healthy cells.
    """
    p1, p2, rep = best_row.promoter1, best_row.promoter2, best_row.repressor
    if any(g not in cache for g in [p1, p2, rep]):
        return

    p1_arr,  K_p1  = cache[p1]
    p2_arr,  K_p2  = cache[p2]
    rep_arr, K_rep = cache[rep]
    K_p = (K_p1 + K_p2) / 2

    gate_out = _or_and_output(p1_arr, p2_arr, rep_arr, K_p, K_rep)
    P_ss     = gate_out * (ALPHA_MAX / GAMMA_DEGRADATION)
    labels_arr = labels.values.astype(np.float32)

    fig, ax = plt.subplots(figsize=(10, 5))
    bins = np.linspace(0, P_ss.max() * 1.05, 80)
    ax.hist(P_ss[labels_arr == 1], bins=bins, alpha=0.6, color="crimson",
            label="Cancer cells", density=True)
    ax.hist(P_ss[labels_arr == 0], bins=bins, alpha=0.6, color="steelblue",
            label="Healthy/immune cells", density=True)
    ax.axvline(LETHAL_THRESHOLD, color="black", linestyle="--", lw=2,
               label=f"Lethal threshold ({LETHAL_THRESHOLD} nM)")
    ax.set_xlabel("Predicted steady-state Caspase-9 (nM)")
    ax.set_ylabel("Density")
    ax.set_title(f"Soft-Logic Gate: ({p1} OR {p2}) AND NOT {rep}\n"
                 f"Kill={best_row.sensitivity:.1f}%  FP={best_row.fp_rate:.3f}%")
    ax.legend(); ax.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(RESULTS_DIR / "best_gate_caspase_distribution.png", dpi=150)
    plt.close()


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    from phase3_scrnaseq_gate_search.sc_preprocessing import load_sc_data, get_expression_matrix
    from phase3_scrnaseq_gate_search.boolean_exhaustive import _compute_de_pools

    print("=== Phase 3 — Soft Logic (Continuous Hill) Gate Search ===\n")
    adata, labels = load_sc_data("data/LUAD.h5ad")
    expr = get_expression_matrix(adata)

    over_pool, under_pool = _compute_de_pools(expr, labels)
    results = run_soft_logic_search(expr, labels, over_pool, under_pool)
    print(f"\nResults saved to: {RESULTS_DIR}")
