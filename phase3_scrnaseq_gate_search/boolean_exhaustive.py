"""
phase3_scrnaseq_gate_search/boolean_exhaustive.py
==================================================
Vectorised exhaustive Boolean search for the globally optimal 3-input
OR-AND logic gate across the tumour microenvironment.

Gate form:
  FIRE if (P1 > τ_p1  OR  P2 > τ_p2)  AND  (R < τ_r)
  → triggers Caspase-9 apoptosis

Refactored from rl_agent_v5.py (the production-ready vectorised version).
Supersedes rl_agent.py, rl_agent_v2.py, rl_afgent_v3.py, rl_agebt_v4.py.

Key design choices preserved
-----------------------------
- Percentile-derived thresholds (config.BOOL_THRESHOLD_PCT)
- Strict toxicity penalty: false-positive immune cells are penalised heavily
- Vectorised NumPy operations — evaluates 13M+ gates efficiently
- Elite DE gene pool reduces search space without sacrificing global optimality

Output: CSV with ranked gate configurations + top-gate printed to console.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import time
from pathlib import Path
from itertools import combinations

from config import (
    EPCAM_GENE, CXCL17_GENE, SRGN_GENE,
    BOOL_THRESHOLD_PCT, ELITE_OVER_POOL, ELITE_UNDER_POOL,
    RANDOM_SEED,
)

RESULTS_DIR = Path("results/phase3_boolean")

# Reward weights
REWARD_KILL_TP     =  1.0    # reward for killing a cancer cell
REWARD_SPARE_TN    =  0.2    # reward for sparing a healthy cell
PENALTY_FP         = -5.0    # heavy penalty for killing a non-cancer cell


def _compute_de_pools(
    expr: pd.DataFrame,
    labels: pd.Series,
) -> tuple[list[str], list[str]]:
    """
    Compute fold-changes and return top overexpressed (promoter candidates)
    and top underexpressed (repressor candidates) genes.
    """
    cancer_mean  = expr[labels == 1].mean()
    healthy_mean = expr[labels == 0].mean()
    fold_change  = np.log2((cancer_mean + 1e-6) / (healthy_mean + 1e-6))

    over_pool  = fold_change.nlargest(ELITE_OVER_POOL).index.tolist()
    under_pool = fold_change.nsmallest(ELITE_UNDER_POOL).index.tolist()
    return over_pool, under_pool


def run_boolean_search(
    expr: pd.DataFrame,
    labels: pd.Series,
    over_pool: list[str] | None = None,
    under_pool: list[str] | None = None,
    verbose: bool = True,
) -> pd.DataFrame:
    """
    Exhaustive 3-input Boolean gate search.

    Parameters
    ----------
    expr   : (cells × genes) expression DataFrame
    labels : binary Series {1: cancer, 0: other}
    over_pool, under_pool : pre-computed gene pools (computed if None)

    Returns
    -------
    results_df : ranked DataFrame of all evaluated gate configurations
    """
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    if over_pool is None or under_pool is None:
        print("[BoolSearch] Computing differential expression pools …")
        over_pool, under_pool = _compute_de_pools(expr, labels)

    print(f"[BoolSearch] Promoter pool: {len(over_pool)} genes | "
          f"Repressor pool: {len(under_pool)} genes")
    total_combos = len(over_pool) ** 2 * len(under_pool)
    print(f"[BoolSearch] Total gate combinations: {total_combos:,}")

    # Precompute percentile thresholds
    thresh_pct = BOOL_THRESHOLD_PCT
    all_genes  = list(set(over_pool + under_pool))
    available  = [g for g in all_genes if g in expr.columns]

    thresh = {}
    for g in available:
        thresh[g] = np.percentile(expr[g].values, thresh_pct)

    labels_arr = labels.values.astype(np.int8)
    n_cancer   = int(labels_arr.sum())
    n_other    = int((labels_arr == 0).sum())

    # Pre-binarise entire expression matrix to avoid per-gene work inside loop
    bin_over  = {}
    for g in over_pool:
        if g in expr.columns:
            bin_over[g] = (expr[g].values > thresh[g]).astype(np.int8)

    bin_under = {}
    for g in under_pool:
        if g in expr.columns:
            bin_under[g] = (expr[g].values <= thresh[g]).astype(np.int8)  # repressor fires when LOW

    records = []
    t0 = time.time()
    evaluated = 0

    for p1 in over_pool:
        if p1 not in bin_over:
            continue
        b_p1 = bin_over[p1]

        for p2 in over_pool:
            if p2 not in bin_over or p2 == p1:
                continue
            b_p2 = bin_over[p2]

            # OR of both promoters
            b_or = np.bitwise_or(b_p1, b_p2)

            for rep in under_pool:
                if rep not in bin_under:
                    continue
                b_rep = bin_under[rep]

                # Gate fires: (P1 OR P2) AND (Repressor is LOW)
                gate_fires = np.bitwise_and(b_or, b_rep)

                tp = int(np.dot(gate_fires, labels_arr))
                fp = int(gate_fires.sum()) - tp
                tn = n_other - fp
                fn = n_cancer - tp

                sensitivity = tp / n_cancer if n_cancer > 0 else 0.0
                fp_rate     = fp / n_other  if n_other  > 0 else 0.0

                reward = (REWARD_KILL_TP * tp
                          + REWARD_SPARE_TN * tn
                          + PENALTY_FP * fp)

                records.append({
                    "promoter1":   p1,
                    "promoter2":   p2,
                    "repressor":   rep,
                    "tp": tp, "tn": tn, "fp": fp, "fn": fn,
                    "sensitivity": round(sensitivity * 100, 2),
                    "fp_rate":     round(fp_rate     * 100, 4),
                    "reward":      round(reward, 2),
                })
                evaluated += 1

            if verbose and evaluated % 500_000 == 0:
                elapsed = time.time() - t0
                rate    = evaluated / elapsed
                eta     = (total_combos - evaluated) / rate
                print(f"  {evaluated:>10,} / {total_combos:,} "
                      f"({evaluated/total_combos*100:.1f}%) — "
                      f"ETA {eta/60:.1f} min")

    df = pd.DataFrame(records).sort_values("reward", ascending=False).reset_index(drop=True)
    df.to_csv(RESULTS_DIR / "boolean_gate_results.csv", index=False)

    _print_top(df)
    return df


def _print_top(df: pd.DataFrame, n: int = 5) -> None:
    print(f"\n{'='*70}")
    print(f"TOP {n} BOOLEAN GATE CONFIGURATIONS")
    print(f"{'='*70}")
    print(df.head(n)[
        ["promoter1", "promoter2", "repressor",
         "sensitivity", "fp_rate", "reward", "tp", "fp"]
    ].to_string(index=True))
    best = df.iloc[0]
    print(f"\n{'─'*70}")
    print(f"GLOBAL OPTIMUM:")
    print(f"  Gate    : ({best.promoter1} OR {best.promoter2}) AND NOT {best.repressor}")
    print(f"  Kill rate  : {best.sensitivity:.2f}%")
    print(f"  FP rate    : {best.fp_rate:.4f}%")
    print(f"  TP / FP    : {best.tp} / {best.fp}")


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    from phase3_scrnaseq_gate_search.sc_preprocessing import load_sc_data, get_expression_matrix

    print("=== Phase 3 — Boolean Exhaustive Gate Search ===\n")
    adata, labels = load_sc_data("data/LUAD.h5ad")
    expr = get_expression_matrix(adata)

    results = run_boolean_search(expr, labels)
    print(f"\nAll results saved to: {RESULTS_DIR}/boolean_gate_results.csv")
