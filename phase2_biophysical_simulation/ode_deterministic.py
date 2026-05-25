"""
phase2_biophysical_simulation/ode_deterministic.py
===================================================
Hill-function ODE simulation of Caspase-9 accumulation kinetics.
Monte Carlo parameter-perturbation robustness analysis.

Consolidates:
  - ode_sim.py
  - sim_monte_validation.py

The ODE system
--------------
  dP/dt = α_max · H_act(miR210) · H_rep(miR486) − γ · P

where
  H_act(x) = x^n / (K_A^n + x^n)          [activating Hill term]
  H_rep(x) = K_R^n / (K_R^n + x^n)         [repressing Hill term]
  P         = Caspase-9 concentration (nM)

Steady state P_ss ≥ LETHAL_THRESHOLD triggers apoptosis.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.integrate import solve_ivp
from pathlib import Path

from config import (
    HILL_COEFF_N, K_ACTIVATION, K_REPRESSION,
    ALPHA_MAX, GAMMA_DEGRADATION, LETHAL_THRESHOLD,
    T_SPAN_HOURS, T_EVAL_POINTS,
    MONTE_CARLO_TRIALS, PARAM_NOISE_PCT,
    RANDOM_SEED,
)

RESULTS_DIR = Path("results/phase2_ode")

# ── Reference microRNA concentrations (nM) ─────────────────────────────────
# Derived from TCGA median expression mapped to physiological range
CANCER_MIR210   = 120.0    # hypoxamir — highly elevated in LUAD tumour
CANCER_MIR486   = 8.0      # tumour suppressor — epigenetically silenced
HEALTHY_MIR210  = 15.0     # low basal hypoxamir
HEALTHY_MIR486  = 95.0     # intact tumour suppressor


def _hill_activate(x: float, K: float, n: float) -> float:
    return x**n / (K**n + x**n)


def _hill_repress(x: float, K: float, n: float) -> float:
    return K**n / (K**n + x**n)


def caspase9_ode(
    t: float,
    state: list[float],
    alpha: float,
    gamma: float,
    K_a: float,
    K_r: float,
    n: float,
    mir210: float,
    mir486: float,
) -> list[float]:
    P = state[0]
    h_act = _hill_activate(mir210, K_a, n)
    h_rep = _hill_repress(mir486, K_r, n)
    dP_dt = alpha * h_act * h_rep - gamma * P
    return [dP_dt]


def simulate_single(
    mir210: float,
    mir486: float,
    alpha: float = ALPHA_MAX,
    gamma: float = GAMMA_DEGRADATION,
    K_a: float   = K_ACTIVATION,
    K_r: float   = K_REPRESSION,
    n: float     = HILL_COEFF_N,
) -> tuple[np.ndarray, np.ndarray]:
    """Run one ODE trajectory.  Returns (time_array, P_array)."""
    t_eval = np.linspace(0, T_SPAN_HOURS, T_EVAL_POINTS)
    sol = solve_ivp(
        caspase9_ode,
        [0, T_SPAN_HOURS],
        [0.0],
        args=(alpha, gamma, K_a, K_r, n, mir210, mir486),
        t_eval=t_eval,
        method="RK45",
        rtol=1e-8, atol=1e-10,
    )
    return sol.t, sol.y[0]


def run_deterministic_comparison(save_plots: bool = True) -> dict:
    """
    Simulate cancer vs. healthy reference trajectories.
    Returns dict with peak concentrations and kill/survival status.
    """
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    t_c, P_c = simulate_single(CANCER_MIR210,  CANCER_MIR486)
    t_h, P_h = simulate_single(HEALTHY_MIR210, HEALTHY_MIR486)

    peak_cancer  = float(P_c.max())
    peak_healthy = float(P_h.max())

    print(f"[ODE] Cancer  peak Caspase-9: {peak_cancer:.1f} nM "
          f"({'APOPTOSIS' if peak_cancer >= LETHAL_THRESHOLD else 'SURVIVED'})")
    print(f"[ODE] Healthy peak Caspase-9: {peak_healthy:.1f} nM "
          f"({'KILLED — FALSE POSITIVE ⚠' if peak_healthy >= LETHAL_THRESHOLD else 'safe'})")

    if save_plots:
        fig, ax = plt.subplots(figsize=(10, 6))
        ax.plot(t_c, P_c, color="crimson",   lw=2.5, label="Cancer cell")
        ax.plot(t_h, P_h, color="steelblue", lw=2.5, label="Healthy cell")
        ax.axhline(LETHAL_THRESHOLD, color="black", linestyle="--",
                   lw=1.5, label=f"Lethal threshold ({LETHAL_THRESHOLD} nM)")
        ax.fill_between(t_c, P_c, LETHAL_THRESHOLD,
                        where=P_c >= LETHAL_THRESHOLD, alpha=0.15, color="crimson")
        ax.set_xlabel("Time (hours)"); ax.set_ylabel("Caspase-9 (nM)")
        ax.set_title("Deterministic ODE — Caspase-9 Accumulation Kinetics")
        ax.legend(); ax.grid(alpha=0.3)
        plt.tight_layout()
        plt.savefig(RESULTS_DIR / "ode_deterministic.png", dpi=150)
        plt.close()

    return {
        "peak_cancer":  peak_cancer,
        "peak_healthy": peak_healthy,
        "cancer_kills": peak_cancer  >= LETHAL_THRESHOLD,
        "healthy_safe": peak_healthy <  LETHAL_THRESHOLD,
    }


def run_monte_carlo(
    n_trials: int = MONTE_CARLO_TRIALS,
    noise_pct: float = PARAM_NOISE_PCT,
) -> pd.DataFrame:
    """
    Perturb α, γ, K_a, K_r simultaneously by ±noise_pct and collect outcomes.
    Computes robustness score = fraction of trials where:
      cancer crosses LETHAL_THRESHOLD AND healthy stays below it.
    """
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(RANDOM_SEED)

    records = []
    for trial in range(n_trials):
        def perturb(v):
            return v * (1 + rng.uniform(-noise_pct, noise_pct))

        t_c, P_c = simulate_single(
            CANCER_MIR210, CANCER_MIR486,
            alpha=perturb(ALPHA_MAX),
            gamma=perturb(GAMMA_DEGRADATION),
            K_a=perturb(K_ACTIVATION),
            K_r=perturb(K_REPRESSION),
        )
        t_h, P_h = simulate_single(
            HEALTHY_MIR210, HEALTHY_MIR486,
            alpha=perturb(ALPHA_MAX),
            gamma=perturb(GAMMA_DEGRADATION),
            K_a=perturb(K_ACTIVATION),
            K_r=perturb(K_REPRESSION),
        )
        records.append({
            "trial":        trial,
            "cancer_peak":  float(P_c.max()),
            "healthy_peak": float(P_h.max()),
            "cancer_kills": float(P_c.max()) >= LETHAL_THRESHOLD,
            "healthy_safe": float(P_h.max()) <  LETHAL_THRESHOLD,
            "robust":       (float(P_c.max()) >= LETHAL_THRESHOLD)
                            and (float(P_h.max()) < LETHAL_THRESHOLD),
        })

    df = pd.DataFrame(records)
    robustness = df["robust"].mean() * 100
    print(f"\n[Monte Carlo] Trials: {n_trials} | "
          f"Robustness: {robustness:.1f}% | "
          f"False positives: {(~df['healthy_safe']).sum()}")

    # Plot
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    for ax, col, label, color in [
        (axes[0], "cancer_peak",  "Cancer",  "crimson"),
        (axes[1], "healthy_peak", "Healthy", "steelblue"),
    ]:
        ax.hist(df[col], bins=40, color=color, alpha=0.75, edgecolor="black")
        ax.axvline(LETHAL_THRESHOLD, color="black", linestyle="--",
                   label=f"Lethal threshold ({LETHAL_THRESHOLD} nM)")
        ax.set_xlabel("Peak Caspase-9 (nM)"); ax.set_ylabel("Trial count")
        ax.set_title(f"Monte Carlo — {label} Cell Peak Distribution")
        ax.legend(); ax.grid(alpha=0.3)
    plt.suptitle(f"Monte Carlo Robustness Analysis ({n_trials} trials, ±{noise_pct*100:.0f}% noise)\n"
                 f"Robustness: {robustness:.1f}%", fontweight="bold")
    plt.tight_layout()
    plt.savefig(RESULTS_DIR / "monte_carlo.png", dpi=150)
    plt.close()

    df.to_csv(RESULTS_DIR / "monte_carlo_results.csv", index=False)
    return df


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    print("=== Phase 2 — Deterministic ODE + Monte Carlo ===\n")
    result = run_deterministic_comparison()
    print()
    mc_df = run_monte_carlo()
    print(f"\nResults saved to: {RESULTS_DIR}")
