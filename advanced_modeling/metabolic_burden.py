"""
advanced_modeling/metabolic_burden.py
======================================
Host-aware resource competition ODE model for the LUAD cellular perceptron.

WHY THIS MODULE EXISTS
----------------------
The PDF critique raises a critical systems-level concern:

  "The introduction of a multi-gene synthetic circuit forces the host cell to
   reallocate its limited ribosome pool away from endogenous life-sustaining
   processes toward synthetic sensors and Caspase-9. This 'metabolic burden'
   generates retroactivity — one module inadvertently depresses another due to
   shared ribosomal bottlenecks — completely destroying the carefully
   calculated activation thresholds."

This module extends the Phase 2 ODE system with a conserved ribosome
variable R_free, modelling:

  1. Ribosome sequestration by each of N_SYNTHETIC_GENES synthetic mRNAs
  2. Retroactive coupling: Caspase-9 production rate drops when ribosomes
     are sequestered by upstream sensor mRNAs
  3. Endogenous gene competition: native mRNAs also compete for R_free
  4. Circuit performance degradation curve vs. synthetic load

The model follows the resource allocation framework of:
  Del Vecchio et al. (2017) Cell Systems
  Gorochowski et al. (2020) ACS Synthetic Biology

ODE System
----------
  dM_i/dt   = α_m · h_i(inputs) − δ_m · M_i                 [mRNA dynamics]
  dP_i/dt   = k_transl · R_bound_i − δ_p · P_i               [protein dynamics]
  R_bound_i = R_free · M_i / (K_R + M_i)                     [ribosome binding]
  R_total   = R_free + Σ R_bound_i + R_endogenous             [conservation]

where h_i is the Hill transfer function for gene i.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.integrate import solve_ivp
from pathlib import Path

from config import (
    TOTAL_RIBOSOMES,
    RIBOSOME_KM,
    N_SYNTHETIC_GENES,
    HILL_COEFF_N,
    K_ACTIVATION, K_REPRESSION,
    ALPHA_MAX, GAMMA_DEGRADATION,
    LETHAL_THRESHOLD,
    T_SPAN_HOURS, T_EVAL_POINTS,
    RANDOM_SEED,
)

RESULTS_DIR = Path("results/advanced_metabolic_burden")


# ── Model parameters ────────────────────────────────────────────────────────

# mRNA dynamics
MRNA_PROD_RATE   = 10.0    # transcripts/hour per gene
MRNA_DEGRAD_RATE = 0.5     # 1/h

# Translation rate per ribosome
TRANSL_RATE = 20.0         # proteins/ribosome/hour

# Ribosome affinity (Michaelis constant)
K_RIBOSOME = RIBOSOME_KM   # nM (mRNA concentration for half-max ribosome occupancy)

# Endogenous gene competition:
# The cell has ~10,000 essential mRNAs competing for ribosomes
N_ENDOGENOUS_GENES   = 10_000
ENDOGENOUS_MRNA_LEVEL = 0.1    # nM per endogenous mRNA
ENDOGENOUS_KM        = 50.0    # nM — endogenous ribosome affinity

# Protein degradation
PROT_DEGRAD_RATE = GAMMA_DEGRADATION   # 1/h

# Cancer cell miRNA inputs
CANCER_MIR210  = 120.0   # nM
CANCER_MIR486  = 8.0     # nM
HEALTHY_MIR210 = 15.0    # nM
HEALTHY_MIR486 = 95.0    # nM


# ── Gene index mapping ───────────────────────────────────────────────────────
# State vector layout:
#   [M_epcam, M_cxcl17, M_srgn, M_casp9,   ← mRNA counts (nM)
#    P_epcam, P_cxcl17, P_srgn, P_casp9,   ← protein counts (nM)
#    R_free]                                 ← free ribosomes (count)

IDX_M = {g: i for i, g in enumerate(["epcam", "cxcl17", "srgn", "casp9"])}
IDX_P = {g: i + 4 for i, g in enumerate(["epcam", "cxcl17", "srgn", "casp9"])}
IDX_R = 8   # free ribosome index
N_STATE = 9


def _hill_act(x, K, n=HILL_COEFF_N):
    return x**n / (K**n + x**n)

def _hill_rep(x, K, n=HILL_COEFF_N):
    return K**n / (K**n + x**n)


def _ribosome_allocation(
    mrna_levels: np.ndarray,
    R_free: float,
) -> np.ndarray:
    """
    Compute ribosome-bound molecules for each synthetic mRNA.
    Michaelis-Menten competitive binding:
      R_bound_i = R_free * M_i / (K_R + M_i)

    Returns array of R_bound for each synthetic gene.
    """
    R_bound = R_free * mrna_levels / (K_RIBOSOME + mrna_levels)
    return np.clip(R_bound, 0, None)


def _endogenous_ribosome_demand(R_free: float) -> float:
    """
    Total ribosomes sequestered by endogenous mRNAs.
    Lumped as a single pool of N_ENDOGENOUS_GENES competing mRNAs.
    """
    total_endogenous_mrna = N_ENDOGENOUS_GENES * ENDOGENOUS_MRNA_LEVEL
    return R_free * total_endogenous_mrna / (ENDOGENOUS_KM + total_endogenous_mrna)


def resource_aware_ode(
    t: float,
    state: list[float],
    mir210: float,
    mir486: float,
    ribosome_load_fraction: float = 1.0,
) -> list[float]:
    """
    Full resource-aware ODE system.

    Parameters
    ----------
    ribosome_load_fraction : 1.0 = full synthetic load;
                             values < 1.0 simulate circuit truncation
    """
    state = np.array(state)

    M_epcam  = max(0, state[IDX_M["epcam"]])
    M_cxcl17 = max(0, state[IDX_M["cxcl17"]])
    M_srgn   = max(0, state[IDX_M["srgn"]])
    M_casp9  = max(0, state[IDX_M["casp9"]])

    P_epcam  = max(0, state[IDX_P["epcam"]])
    P_cxcl17 = max(0, state[IDX_P["cxcl17"]])
    P_srgn   = max(0, state[IDX_P["srgn"]])
    P_casp9  = max(0, state[IDX_P["casp9"]])

    R_free   = max(0, state[IDX_R])

    # Ribosome allocation (competitive)
    mrna_arr = np.array([M_epcam, M_cxcl17, M_srgn, M_casp9]) * ribosome_load_fraction
    R_bound  = _ribosome_allocation(mrna_arr, R_free)
    R_endo   = _endogenous_ribosome_demand(R_free)

    # Ribosome conservation (enforce via algebraic constraint)
    R_total_used = R_bound.sum() + R_endo
    R_free_new   = max(0, TOTAL_RIBOSOMES - R_total_used)

    # Effective translation rates (ribosome-limited)
    transl_epcam  = TRANSL_RATE * R_bound[0]
    transl_cxcl17 = TRANSL_RATE * R_bound[1]
    transl_srgn   = TRANSL_RATE * R_bound[2]
    transl_casp9  = TRANSL_RATE * R_bound[3]

    # Circuit logic: Caspase-9 mRNA produced proportional to gate output
    h_epcam  = _hill_act(mir210,  K_ACTIVATION)
    h_cxcl17 = _hill_act(mir210,  K_ACTIVATION * 1.2)   # CXCL17 slightly lower affinity
    h_srgn   = _hill_rep(mir486,  K_REPRESSION)

    # Soft OR of EPCAM and CXCL17 promoters
    gate_or   = 1 - (1 - h_epcam) * (1 - h_cxcl17)
    gate_out  = gate_or * h_srgn   # AND NOT SRGN

    # mRNA ODEs
    dM_epcam  = MRNA_PROD_RATE * h_epcam  - MRNA_DEGRAD_RATE * M_epcam
    dM_cxcl17 = MRNA_PROD_RATE * h_cxcl17 - MRNA_DEGRAD_RATE * M_cxcl17
    dM_srgn   = MRNA_PROD_RATE * (1 - h_srgn) - MRNA_DEGRAD_RATE * M_srgn  # srgn repressor
    dM_casp9  = ALPHA_MAX * gate_out - MRNA_DEGRAD_RATE * M_casp9

    # Protein ODEs (ribosome-limited translation)
    dP_epcam  = transl_epcam  - PROT_DEGRAD_RATE * P_epcam
    dP_cxcl17 = transl_cxcl17 - PROT_DEGRAD_RATE * P_cxcl17
    dP_srgn   = transl_srgn   - PROT_DEGRAD_RATE * P_srgn
    dP_casp9  = transl_casp9  - PROT_DEGRAD_RATE * P_casp9

    # R_free is determined algebraically; ODE drives it toward equilibrium
    dR_free = (TOTAL_RIBOSOMES - R_free_new - R_free) * 10.0   # fast relaxation

    return [dM_epcam, dM_cxcl17, dM_srgn, dM_casp9,
            dP_epcam, dP_cxcl17, dP_srgn, dP_casp9,
            dR_free]


def simulate_with_burden(
    mir210: float,
    mir486: float,
    ribosome_load_fraction: float = 1.0,
    label: str = "",
) -> tuple[np.ndarray, np.ndarray]:
    """Run a single resource-aware trajectory."""
    y0 = [0.0] * N_STATE
    y0[IDX_R] = float(TOTAL_RIBOSOMES)   # start with all ribosomes free

    t_eval = np.linspace(0, T_SPAN_HOURS, T_EVAL_POINTS)
    sol = solve_ivp(
        resource_aware_ode,
        [0, T_SPAN_HOURS],
        y0,
        args=(mir210, mir486, ribosome_load_fraction),
        t_eval=t_eval,
        method="RK45",
        rtol=1e-6, atol=1e-8,
        max_step=0.1,
    )
    return sol.t, sol.y


def run_burden_sweep(
    load_fractions: list[float] | None = None,
) -> pd.DataFrame:
    """
    Sweep ribosome load fractions from 0.1 (minimal burden)
    to 1.0 (full circuit) and measure Caspase-9 peak concentration.

    Demonstrates how metabolic burden degrades circuit performance.
    """
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    if load_fractions is None:
        load_fractions = np.linspace(0.1, 1.5, 30).tolist()

    print(f"[MetabolicBurden] Sweeping {len(load_fractions)} load fractions …")

    records = []
    for frac in load_fractions:
        # Cancer cell trajectory
        t_c, Y_c = simulate_with_burden(CANCER_MIR210,  CANCER_MIR486,  frac)
        # Healthy cell trajectory
        t_h, Y_h = simulate_with_burden(HEALTHY_MIR210, HEALTHY_MIR486, frac)

        P_casp9_cancer  = Y_c[IDX_P["casp9"]].max()
        P_casp9_healthy = Y_h[IDX_P["casp9"]].max()
        R_free_cancer   = Y_c[IDX_R].min()   # minimum free ribosomes during trajectory
        R_depletion_pct = (1 - R_free_cancer / TOTAL_RIBOSOMES) * 100

        records.append({
            "load_fraction":    round(frac, 3),
            "P_casp9_cancer":   round(P_casp9_cancer,  2),
            "P_casp9_healthy":  round(P_casp9_healthy, 2),
            "cancer_kills":     P_casp9_cancer  >= LETHAL_THRESHOLD,
            "healthy_safe":     P_casp9_healthy <  LETHAL_THRESHOLD,
            "R_free_min":       round(R_free_cancer, 1),
            "R_depletion_pct":  round(R_depletion_pct, 1),
            "circuit_intact":   (P_casp9_cancer >= LETHAL_THRESHOLD)
                                 and (P_casp9_healthy < LETHAL_THRESHOLD),
        })
        print(f"  Load={frac:.2f} | Casp9_cancer={P_casp9_cancer:.1f} nM | "
              f"Casp9_healthy={P_casp9_healthy:.1f} nM | "
              f"R_free_min={R_free_cancer:.0f} | "
              f"{'✓' if records[-1]['circuit_intact'] else '✗'}")

    df = pd.DataFrame(records)
    _plot_burden_sweep(df)
    _plot_reference_trajectories()
    df.to_csv(RESULTS_DIR / "burden_sweep.csv", index=False)

    # Summary
    n_intact = df["circuit_intact"].sum()
    max_safe_load = df[df["circuit_intact"]]["load_fraction"].max() if n_intact > 0 else 0.0

    print(f"\n{'='*60}")
    print(f"METABOLIC BURDEN SUMMARY")
    print(f"{'='*60}")
    print(f"  Circuit intact at {n_intact}/{len(df)} load fractions tested")
    print(f"  Maximum safe load fraction: {max_safe_load:.2f}")
    if max_safe_load < 1.0:
        print(f"  ⚠ WARNING: Full circuit (load=1.0) may fail under severe ribosome depletion.")
        print(f"    Consider promoter weakening, mRNA decay rate tuning, or")
        print(f"    distributing circuit across a microbial consortium architecture.")
    else:
        print(f"  ✓ Circuit remains functional even under {max_safe_load:.1f}x synthetic load.")

    return df


def _plot_burden_sweep(df: pd.DataFrame) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(16, 5))

    # Panel 1: Caspase-9 peak vs load
    ax = axes[0]
    ax.plot(df["load_fraction"], df["P_casp9_cancer"],  lw=2.5, color="crimson",
            label="Cancer cell")
    ax.plot(df["load_fraction"], df["P_casp9_healthy"], lw=2.5, color="steelblue",
            label="Healthy cell")
    ax.axhline(LETHAL_THRESHOLD, color="black", linestyle="--", lw=1.5,
               label=f"Lethal threshold ({LETHAL_THRESHOLD} nM)")
    ax.set_xlabel("Synthetic load fraction"); ax.set_ylabel("Peak Caspase-9 (nM)")
    ax.set_title("Circuit Output vs. Ribosome Load"); ax.legend(); ax.grid(alpha=0.3)

    # Panel 2: Ribosome depletion
    ax = axes[1]
    ax.plot(df["load_fraction"], df["R_depletion_pct"], lw=2.5, color="darkorange")
    ax.axhline(80, color="red", linestyle="--", label="80% depletion danger zone")
    ax.set_xlabel("Synthetic load fraction"); ax.set_ylabel("Max ribosome depletion (%)")
    ax.set_title("Ribosome Depletion vs. Synthetic Load"); ax.legend(); ax.grid(alpha=0.3)

    # Panel 3: Circuit integrity map
    ax = axes[2]
    colors = ["#2ecc71" if v else "#e74c3c" for v in df["circuit_intact"]]
    ax.bar(df["load_fraction"], [1]*len(df),
           color=colors, edgecolor="black", linewidth=0.4,
           width=(df["load_fraction"].max() - df["load_fraction"].min()) / len(df))
    ax.set_xlabel("Synthetic load fraction"); ax.set_yticks([])
    ax.set_title("Circuit Integrity Map\n(green=intact, red=failed)")
    ax.grid(alpha=0.3, axis="x")

    plt.suptitle("Metabolic Burden Analysis — Resource Competition ODE Model",
                 fontweight="bold", y=1.02)
    plt.tight_layout()
    plt.savefig(RESULTS_DIR / "burden_sweep.png", dpi=150)
    plt.close()


def _plot_reference_trajectories() -> None:
    """Plot full state trajectories at full load for visual inspection."""
    fig, axes = plt.subplots(2, 2, figsize=(14, 8))
    gene_labels = ["EPCAM sensor", "CXCL17 sensor", "SRGN repressor", "Caspase-9"]
    colors_c = ["#e74c3c", "#e67e22", "#9b59b6", "#c0392b"]
    colors_h = ["#3498db", "#2ecc71", "#1abc9c", "#2980b9"]

    t_c, Y_c = simulate_with_burden(CANCER_MIR210,  CANCER_MIR486,  1.0)
    t_h, Y_h = simulate_with_burden(HEALTHY_MIR210, HEALTHY_MIR486, 1.0)

    for i, (gene, cc, hc) in enumerate(zip(gene_labels, colors_c, colors_h)):
        ax = axes[i // 2][i % 2]
        pi = IDX_P[list(IDX_P.keys())[i]]
        ax.plot(t_c, Y_c[pi], lw=2, color=cc, label="Cancer")
        ax.plot(t_h, Y_h[pi], lw=2, color=hc, label="Healthy")
        if gene == "Caspase-9":
            ax.axhline(LETHAL_THRESHOLD, color="black", linestyle="--",
                       label=f"Lethal ({LETHAL_THRESHOLD} nM)")
        ax.set_title(f"Protein: {gene}"); ax.set_xlabel("Time (h)")
        ax.set_ylabel("Concentration (nM)"); ax.legend(fontsize=8); ax.grid(alpha=0.3)

    plt.suptitle("Resource-Aware ODE — Protein Dynamics (Full Load)",
                 fontweight="bold")
    plt.tight_layout()
    plt.savefig(RESULTS_DIR / "protein_trajectories.png", dpi=150)
    plt.close()


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    print("=== Advanced Modeling — Metabolic Burden & Resource Competition ===\n")
    df = run_burden_sweep()
    print(f"\nResults saved to: {RESULTS_DIR}")
