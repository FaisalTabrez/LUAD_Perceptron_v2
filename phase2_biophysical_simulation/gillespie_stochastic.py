"""
phase2_biophysical_simulation/gillespie_stochastic.py
======================================================
Gillespie Stochastic Simulation Algorithm (SSA) for Caspase-9 accumulation.

WHY THIS MODULE EXISTS
----------------------
The critical review identifies the primary vulnerability of Phase 2:

  "Continuous ODE models strictly capture mean population behaviour and cannot
   capture fatal single-cell stochastic anomalies. A random transcriptional
   burst of miR-210, or a transient drop in miR-486, could briefly spike
   Caspase-9 past the 150 nM lethal threshold, accidentally killing a healthy cell."

CALIBRATION STRATEGY
--------------------
The SSA uses a single-species (Caspase-9 protein count) model calibrated
directly against the Phase 2 ODE, ensuring both models agree at the mean.

ODE:  dP/dt = alpha_eff - gamma * P
  where alpha_eff = alpha_max * H_act(miR210) * H_rep(miR486)   [nM/h]

SSA:  Two reactions
  R1 -- Production:  null  ->  P   propensity = lambda_prod  [molecules/h]
  R2 -- Degradation: P    ->  null  propensity = gamma * P    [1/h per molecule]

Calibration:
  lambda_prod = alpha_eff [nM/h] * (Na * V * 1e-9) [molecules/nM]

This guarantees the SSA mean trajectory matches the ODE exactly, while
adding biologically realistic discrete-molecule noise around that mean.

Key safety question answered:
  Q: What is P(a healthy cell crosses the 150 nM Caspase-9 threshold
     due to intrinsic transcriptional noise alone)?
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from pathlib import Path

from config import (
    HILL_COEFF_N, K_ACTIVATION, K_REPRESSION,
    ALPHA_MAX, GAMMA_DEGRADATION, LETHAL_THRESHOLD,
    GILLESPIE_TRIALS, GILLESPIE_T_END,
    CELL_VOLUME_LITRES, AVOGADRO,
    RANDOM_SEED,
)

RESULTS_DIR = Path("results/phase2_gillespie")


# -- Unit conversions --------------------------------------------------------

def nM_to_count(nM: float) -> int:
    """Convert nanomolar concentration to discrete molecule count in one cell."""
    return max(1, round(nM * 1e-9 * CELL_VOLUME_LITRES * AVOGADRO))

def count_to_nM(count: float) -> float:
    """Convert molecule count back to nanomolar."""
    return count / (CELL_VOLUME_LITRES * AVOGADRO) * 1e9

# Molecules-per-nM conversion factor (used to calibrate production rate)
MOLECULES_PER_NM = CELL_VOLUME_LITRES * AVOGADRO * 1e-9


# -- Hill functions ----------------------------------------------------------

def _hill_activate(x_nM: float, K: float, n: float) -> float:
    return x_nM**n / (K**n + x_nM**n)

def _hill_repress(x_nM: float, K: float, n: float) -> float:
    return K**n / (K**n + x_nM**n)


# -- Effective production rate calibrated to ODE ----------------------------

def _eff_prod_rate_molecules_per_h(mir210_nM: float, mir486_nM: float) -> float:
    """
    Production rate in molecules/h, calibrated to match the ODE mean.
    ODE: alpha_eff [nM/h] * MOLECULES_PER_NM = molecules/h
    """
    h_act = _hill_activate(mir210_nM, K_ACTIVATION, HILL_COEFF_N)
    h_rep = _hill_repress(mir486_nM,  K_REPRESSION, HILL_COEFF_N)
    alpha_eff_nM_per_h = ALPHA_MAX * h_act * h_rep
    return alpha_eff_nM_per_h * MOLECULES_PER_NM


# -- Reference miRNA concentrations -----------------------------------------

CANCER_MIR210   = 120.0
CANCER_MIR486   = 8.0
HEALTHY_MIR210  = 15.0
HEALTHY_MIR486  = 95.0

LETHAL_COUNT = nM_to_count(LETHAL_THRESHOLD)


def _print_calibration_info(mir210: float, mir486: float, label: str) -> None:
    prod   = _eff_prod_rate_molecules_per_h(mir210, mir486)
    ss_mol = prod / GAMMA_DEGRADATION
    ss_nM  = count_to_nM(ss_mol)
    print(f"  [{label}] ODE-calibrated production rate : {prod:.1f} molecules/h")
    print(f"           Expected SS Caspase-9 (ODE mean): {ss_mol:.0f} mol ({ss_nM:.1f} nM)")
    print(f"           Lethal threshold                : {LETHAL_COUNT} mol ({LETHAL_THRESHOLD} nM)")


# -- Single-species Gillespie trajectory ------------------------------------

def gillespie_trajectory(
    mir210_nM: float,
    mir486_nM: float,
    t_end: float = GILLESPIE_T_END,
    rng: np.random.Generator | None = None,
    return_full_trace: bool = False,
) -> tuple[list[float], list[int]]:
    """
    Run one Gillespie SSA trajectory for Caspase-9 protein count.

    Reactions:
      R1: null  ->  P    propensity a1 = lambda_prod  (molecules/h, constant)
      R2: P    ->  null   propensity a2 = gamma * P    (1/h)

    The production rate lambda_prod is fixed (miRNA concentrations treated as
    constant over the 48-h window), calibrated to the ODE.
    """
    if rng is None:
        rng = np.random.default_rng(RANDOM_SEED)

    lambda_prod = _eff_prod_rate_molecules_per_h(mir210_nM, mir486_nM)

    P = 0
    t = 0.0

    times    = [t]
    proteins = [P]

    while t < t_end:
        a1 = lambda_prod
        a2 = GAMMA_DEGRADATION * P
        a_total = a1 + a2

        if a_total <= 0:
            break

        # Time to next event (exponential inter-event time)
        dt = rng.exponential(1.0 / a_total)
        t += dt
        if t > t_end:
            break

        # Select which reaction fires
        if rng.random() * a_total < a1:
            P += 1           # R1: production
        else:
            P = max(0, P - 1)  # R2: degradation

        if return_full_trace:
            times.append(t)
            proteins.append(P)

    if not return_full_trace:
        times    = [0.0, t]
        proteins = [0,   P]

    return times, proteins


# -- Bulk analysis -----------------------------------------------------------

def run_gillespie_analysis(
    cell_type: str = "healthy",
    n_trials: int = GILLESPIE_TRIALS,
) -> dict:
    """
    Run n_trials Gillespie SSA trajectories and compute P(lethal crossing).

    Parameters
    ----------
    cell_type : "healthy" or "cancer"
    n_trials  : number of independent trajectories

    Returns
    -------
    Summary dict with p_lethal and peak concentration statistics.
    """
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    mir210 = HEALTHY_MIR210 if cell_type == "healthy" else CANCER_MIR210
    mir486 = HEALTHY_MIR486 if cell_type == "healthy" else CANCER_MIR486

    rng = np.random.default_rng(RANDOM_SEED)

    print(f"\n[Gillespie] Running {n_trials:,} trajectories for {cell_type} cell ...")
    _print_calibration_info(mir210, mir486, cell_type)

    crossed         = 0
    peak_counts     = []
    traces_for_plot = []

    t_grid = np.linspace(0, GILLESPIE_T_END, 300)

    for trial in range(n_trials):
        save_trace = trial < 200
        times, proteins = gillespie_trajectory(
            mir210, mir486, rng=rng, return_full_trace=save_trace,
        )
        peak = max(proteins)
        peak_counts.append(peak)
        if peak >= LETHAL_COUNT:
            crossed += 1

        if save_trace:
            interp = np.interp(t_grid, times, proteins)
            traces_for_plot.append(interp)

        if (trial + 1) % max(1, n_trials // 10) == 0:
            print(f"  Completed {trial+1:,}/{n_trials:,} ...")

    p_lethal = crossed / n_trials
    peak_arr = np.array(peak_counts, dtype=float)
    peak_nM  = np.array([count_to_nM(p) for p in peak_arr])

    print(f"\n  {'='*50}")
    print(f"  Cell type         : {cell_type}")
    print(f"  Trials            : {n_trials:,}")
    print(f"  Lethal crossings  : {crossed:,}")
    print(f"  P(lethal crossing): {p_lethal:.4%}")
    print(f"  Mean peak (nM)    : {peak_nM.mean():.1f} +/- {peak_nM.std():.1f}")
    print(f"  Max  peak (nM)    : {peak_nM.max():.1f}")
    print(f"  {'='*50}")

    _plot_traces(t_grid, traces_for_plot, cell_type, p_lethal, n_trials, mir210, mir486)
    _plot_peak_histogram(peak_nM, cell_type, p_lethal)

    results = {
        "cell_type":    cell_type,
        "n_trials":     n_trials,
        "crossed":      crossed,
        "p_lethal":     p_lethal,
        "mean_peak_nM": float(peak_nM.mean()),
        "max_peak_nM":  float(peak_nM.max()),
        "std_peak_nM":  float(peak_nM.std()),
    }
    pd.DataFrame([results]).to_csv(
        RESULTS_DIR / f"gillespie_summary_{cell_type}.csv", index=False
    )
    return results


# -- Plot helpers ------------------------------------------------------------

def _plot_traces(t_grid, traces, cell_type, p_lethal, n_trials, mir210, mir486) -> None:
    color = "steelblue" if cell_type == "healthy" else "crimson"
    traces_nM = [[count_to_nM(v) for v in tr] for tr in traces[:50]]

    fig, ax = plt.subplots(figsize=(12, 5))
    for tr in traces_nM:
        ax.plot(t_grid, tr, color=color, alpha=0.08, lw=0.8)

    ax.axhline(LETHAL_THRESHOLD, color="black", linestyle="--", lw=1.5,
               label=f"Lethal threshold ({LETHAL_THRESHOLD} nM)")

    # ODE steady-state reference
    ss_nM = count_to_nM(_eff_prod_rate_molecules_per_h(mir210, mir486) / GAMMA_DEGRADATION)
    ax.axhline(ss_nM, color="darkgreen", linestyle=":", lw=1.5,
               label=f"ODE steady-state ({ss_nM:.1f} nM)")

    ax.set_xlabel("Time (h)"); ax.set_ylabel("Caspase-9 (nM)")
    ax.set_title(
        f"Gillespie SSA — {cell_type.capitalize()} Cell "
        f"(first 50 of {n_trials:,} shown)\n"
        f"P(lethal crossing) = {p_lethal:.4%}"
    )
    ax.legend(); ax.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(RESULTS_DIR / f"trajectories_{cell_type}.png", dpi=150)
    plt.close()


def _plot_peak_histogram(peak_nM, cell_type, p_lethal) -> None:
    color = "steelblue" if cell_type == "healthy" else "crimson"
    fig, ax = plt.subplots(figsize=(9, 5))
    ax.hist(peak_nM, bins=60, color=color, alpha=0.75, edgecolor="black")
    ax.axvline(LETHAL_THRESHOLD, color="black", linestyle="--", lw=2,
               label=f"Lethal threshold ({LETHAL_THRESHOLD} nM)")
    ax.set_xlabel("Peak Caspase-9 (nM)"); ax.set_ylabel("Trial count")
    ax.set_title(
        f"Gillespie Peak Distribution — {cell_type.capitalize()} Cell\n"
        f"P(lethal) = {p_lethal:.4%}"
    )
    ax.legend(); ax.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(RESULTS_DIR / f"peak_histogram_{cell_type}.png", dpi=150)
    plt.close()


# -- CLI ---------------------------------------------------------------------

if __name__ == "__main__":
    print("=== Phase 2 -- Gillespie Stochastic Simulation (ODE-calibrated) ===")
    print(f"Lethal threshold: {LETHAL_THRESHOLD} nM = {LETHAL_COUNT} molecules\n")

    healthy_res = run_gillespie_analysis("healthy", n_trials=GILLESPIE_TRIALS)
    cancer_res  = run_gillespie_analysis("cancer",  n_trials=GILLESPIE_TRIALS)

    print(f"\n{'='*60}")
    print("STOCHASTIC SAFETY SUMMARY")
    print(f"{'='*60}")
    print(f"  Healthy cell P(lethal crossing): {healthy_res['p_lethal']:.4%}")
    print(f"  Cancer  cell P(lethal crossing): {cancer_res['p_lethal']:.4%}")
    print(f"  Results saved to: {RESULTS_DIR}")
