"""
advanced_modeling/evolutionary_escape.py
=========================================
Stochastic tumour evolutionary escape simulation.

WHY THIS MODULE EXISTS
----------------------
The PDF critique flags a critical gap:

  "Cancer is fundamentally an evolutionary process. A cellular perceptron
   exerts massive selective pressure on the tumour. The tumour will
   inevitably attempt to escape through EMT, target-sequence mutation,
   or genomic amplification of the safety repressor.
   A stochastic Birth-Death / Moran process simulation is strictly required."

This module implements three escape mechanisms in a unified Moran process:

  MECHANISM 1 — Epithelial-Mesenchymal Transition (EMT)
    EPCAM is epigenetically silenced → cell escapes EPCAM sensor.
    Defended by CXCL17 OR gate, but full EMT can silence both.

  MECHANISM 2 — Target Sequence Mutation
    Single-nucleotide polymorphism within the 30-nt trigger window
    disrupts toehold switch binding, disabling the sensor.

  MECHANISM 3 — Repressor Amplification
    Focal genomic amplification of SRGN-like sequences or synthetic
    repressor genes overwhelms the circuit's logic.

Output
------
- Survival curves (fraction of circuit-sensitive cells over time)
- Time-to-relapse distribution
- Recommended circuit modifications to slow escape
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path
from dataclasses import dataclass, field
from typing import Literal

from config import (
    TUMOR_INIT_SIZE,
    MUTATION_RATE,
    EMT_FITNESS_COST,
    CIRCUIT_KILL_RATE,
    MORAN_STEPS,
    RANDOM_SEED,
)

RESULTS_DIR = Path("results/advanced_evolutionary_escape")


# ── Cell phenotype definitions ───────────────────────────────────────────────

@dataclass
class CellPhenotype:
    """Represents a cell's resistance status across 3 escape axes."""
    emt_escaped:       bool  = False   # EPCAM silenced via EMT
    trigger_mutated:   bool  = False   # SNP in toehold trigger window
    repressor_amplified: bool = False  # SRGN amplification
    division_count:    int   = 0

    @property
    def n_escape_mechanisms(self) -> int:
        return sum([self.emt_escaped, self.trigger_mutated, self.repressor_amplified])

    @property
    def circuit_sensitive(self) -> bool:
        """Cell is still killed by the circuit only if 0 escape mechanisms active."""
        return self.n_escape_mechanisms == 0

    @property
    def fitness(self) -> float:
        """
        Relative fitness of this phenotype.
        - Baseline cancer cell: 1.0
        - EMT imposes cost (mesenchymal state is metabolically demanding)
        - Trigger mutation is neutral (passenger-like)
        - Repressor amplification imposes slight metabolic cost
        """
        f = 1.0
        if self.emt_escaped:
            f -= EMT_FITNESS_COST
        if self.repressor_amplified:
            f -= 0.03
        return max(0.01, f)


# ── Population state ─────────────────────────────────────────────────────────

@dataclass
class TumourPopulation:
    cells: list[CellPhenotype] = field(default_factory=list)

    def __len__(self) -> int:
        return len(self.cells)

    @property
    def n_sensitive(self) -> int:
        return sum(c.circuit_sensitive for c in self.cells)

    @property
    def n_emt(self) -> int:
        return sum(c.emt_escaped for c in self.cells)

    @property
    def n_trigger_mut(self) -> int:
        return sum(c.trigger_mutated for c in self.cells)

    @property
    def n_repressor_amp(self) -> int:
        return sum(c.repressor_amplified for c in self.cells)

    @property
    def fully_escaped(self) -> bool:
        """Relapse declared when <5% of cells remain circuit-sensitive."""
        if len(self.cells) == 0:
            return True
        return self.n_sensitive / len(self.cells) < 0.05


# ── Moran process simulation ─────────────────────────────────────────────────

def _apply_circuit_killing(
    pop: TumourPopulation,
    kill_rate: float,
    rng: np.random.Generator,
) -> TumourPopulation:
    """
    Remove circuit-sensitive cells with probability kill_rate per cycle.
    This simulates one administration cycle of the perceptron therapy.
    """
    survivors = []
    for cell in pop.cells:
        if cell.circuit_sensitive and rng.random() < kill_rate:
            continue    # cell killed
        survivors.append(cell)
    pop.cells = survivors
    return pop


def _moran_birth_death_step(
    pop: TumourPopulation,
    rng: np.random.Generator,
    mutation_rate: float = MUTATION_RATE,
) -> TumourPopulation:
    """
    One Moran step: choose one cell to divide (fitness-proportional),
    choose one cell to die (uniform random), apply mutations.
    """
    N = len(pop.cells)
    if N == 0:
        return pop

    # Birth: fitness-proportional selection
    fitnesses = np.array([c.fitness for c in pop.cells])
    probs     = fitnesses / fitnesses.sum()
    parent_idx = int(rng.choice(N, p=probs))
    parent     = pop.cells[parent_idx]

    # Create daughter cell (copy of parent)
    daughter = CellPhenotype(
        emt_escaped=parent.emt_escaped,
        trigger_mutated=parent.trigger_mutated,
        repressor_amplified=parent.repressor_amplified,
        division_count=parent.division_count + 1,
    )

    # Stochastic mutation acquisition
    if rng.random() < mutation_rate * 10:   # EMT — epigenetic, higher rate
        daughter.emt_escaped = True
    if rng.random() < mutation_rate:        # point mutation in trigger window
        daughter.trigger_mutated = True
    if rng.random() < mutation_rate * 3:    # focal amplification
        daughter.repressor_amplified = True

    # Death: uniform random
    death_idx = int(rng.integers(0, N))
    pop.cells.pop(death_idx)
    pop.cells.append(daughter)
    return pop


def run_moran_simulation(
    n_cycles: int = 200,
    moran_steps_per_cycle: int = 500,
    n_runs: int = 50,
    kill_rate: float = CIRCUIT_KILL_RATE,
    mutation_rate: float = MUTATION_RATE,
    verbose: bool = True,
) -> pd.DataFrame:
    """
    Run n_runs independent Moran process simulations.

    Each "cycle" represents one therapy administration (e.g., aerosol dose).
    Between cycles, the Moran process runs moran_steps_per_cycle to allow
    evolutionary dynamics (neutral drift + selection for resistance).

    Returns a DataFrame with per-cycle population statistics averaged over runs.
    """
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(RANDOM_SEED)

    print(f"[EvolutionaryEscape] Running {n_runs} Moran simulations × "
          f"{n_cycles} therapy cycles …")
    print(f"  Initial tumour size: {TUMOR_INIT_SIZE:,} cells")
    print(f"  Kill rate per cycle: {kill_rate:.0%}")
    print(f"  Mutation rate:       {mutation_rate:.2e} per division")

    all_records = []
    relapse_times = []

    for run in range(n_runs):
        # Initialise homogeneous sensitive population
        pop = TumourPopulation(
            cells=[CellPhenotype() for _ in range(TUMOR_INIT_SIZE)]
        )
        relapsed = False
        relapse_cycle = None

        for cycle in range(n_cycles):
            # Therapy: kill sensitive cells
            pop = _apply_circuit_killing(pop, kill_rate, rng)

            # Population collapse check
            if len(pop.cells) == 0:
                relapsed = False
                break

            # Evolutionary dynamics between doses
            for _ in range(moran_steps_per_cycle):
                pop = _moran_birth_death_step(pop, rng, mutation_rate)

            frac_sensitive = pop.n_sensitive / len(pop.cells)
            frac_emt       = pop.n_emt       / len(pop.cells)
            frac_trig_mut  = pop.n_trigger_mut / len(pop.cells)
            frac_rep_amp   = pop.n_repressor_amp / len(pop.cells)

            all_records.append({
                "run":             run,
                "cycle":           cycle,
                "pop_size":        len(pop.cells),
                "frac_sensitive":  frac_sensitive,
                "frac_emt":        frac_emt,
                "frac_trig_mut":   frac_trig_mut,
                "frac_rep_amp":    frac_rep_amp,
                "n_sensitive":     pop.n_sensitive,
            })

            # Relapse detection
            if not relapsed and pop.fully_escaped:
                relapsed     = True
                relapse_cycle = cycle
                relapse_times.append(cycle)

        if not relapsed and len(pop.cells) > 0 and not pop.fully_escaped:
            relapse_times.append(n_cycles)   # no relapse within simulation window

        if (run + 1) % 10 == 0 and verbose:
            print(f"  Run {run+1}/{n_runs} — "
                  f"{'Relapsed at cycle ' + str(relapse_cycle) if relapse_cycle else 'No relapse'}")

    df = pd.DataFrame(all_records)
    relapse_arr = np.array(relapse_times)

    # Summary — guard against all-no-relapse case (empty slice)
    did_relapse  = relapse_arr < n_cycles
    n_relapsed   = int(did_relapse.sum())
    pct_relapsed = n_relapsed / max(n_runs, 1) * 100
    median_relapse = float(np.median(relapse_arr[did_relapse])) if n_relapsed > 0 else None

    print(f"\n{'='*60}")
    print(f"EVOLUTIONARY ESCAPE SUMMARY ({n_runs} runs)")
    print(f"{'='*60}")
    print(f"  Runs with relapse   : {n_relapsed} / {n_runs} ({pct_relapsed:.1f}%)")
    if median_relapse is not None:
        print(f"  Median relapse cycle: {median_relapse:.0f}")
    else:
        print(f"  Median relapse cycle: N/A (no relapse within {n_cycles} cycles)")
    print(f"  Dominant escape mechanism: {_dominant_mechanism(df)}")

    _plot_survival_curves(df, n_runs, n_cycles)
    _plot_escape_mechanism_dynamics(df, n_cycles)
    _plot_relapse_histogram(relapse_arr, n_cycles)

    df.to_csv(RESULTS_DIR / "moran_simulation.csv", index=False)
    pd.DataFrame({
        "run": range(n_runs),
        "relapse_cycle": relapse_times,
        "relapsed": [t < n_cycles for t in relapse_times],
    }).to_csv(RESULTS_DIR / "relapse_times.csv", index=False)

    return df


def _dominant_mechanism(df: pd.DataFrame) -> str:
    last_cycles = df[df["cycle"] == df["cycle"].max()]
    means = {
        "EMT":               last_cycles["frac_emt"].mean(),
        "Trigger mutation":  last_cycles["frac_trig_mut"].mean(),
        "Repressor amplif.": last_cycles["frac_rep_amp"].mean(),
    }
    return max(means, key=means.get)


def _plot_survival_curves(df, n_runs, n_cycles) -> None:
    agg = df.groupby("cycle")["frac_sensitive"].agg(["mean", "std"]).reset_index()
    fig, ax = plt.subplots(figsize=(11, 5))
    ax.plot(agg["cycle"], agg["mean"], color="crimson", lw=2.5,
            label="Mean fraction circuit-sensitive")
    ax.fill_between(agg["cycle"],
                    np.maximum(0, agg["mean"] - agg["std"]),
                    np.minimum(1, agg["mean"] + agg["std"]),
                    alpha=0.2, color="crimson", label="±1 SD across runs")
    ax.axhline(0.05, color="black", linestyle="--", lw=1.5,
               label="Relapse threshold (5% sensitive)")
    ax.set_xlabel("Therapy cycle"); ax.set_ylabel("Fraction circuit-sensitive cells")
    ax.set_title(f"Tumour Evolutionary Escape — Survival Curve\n"
                 f"({n_runs} independent Moran simulations, kill_rate={CIRCUIT_KILL_RATE:.0%})")
    ax.legend(); ax.grid(alpha=0.3); ax.set_xlim([0, n_cycles])
    plt.tight_layout()
    plt.savefig(RESULTS_DIR / "survival_curves.png", dpi=150)
    plt.close()


def _plot_escape_mechanism_dynamics(df, n_cycles) -> None:
    agg = df.groupby("cycle")[
        ["frac_emt", "frac_trig_mut", "frac_rep_amp"]
    ].mean().reset_index()
    fig, ax = plt.subplots(figsize=(11, 5))
    ax.stackplot(agg["cycle"],
                 agg["frac_emt"],
                 agg["frac_trig_mut"],
                 agg["frac_rep_amp"],
                 labels=["EMT escape", "Trigger mutation", "Repressor amplification"],
                 colors=["#e74c3c", "#e67e22", "#9b59b6"], alpha=0.8)
    ax.set_xlabel("Therapy cycle")
    ax.set_ylabel("Mean fraction of population")
    ax.set_title("Escape Mechanism Dynamics (stacked, averaged over runs)")
    ax.legend(loc="upper left"); ax.grid(alpha=0.2)
    ax.set_xlim([0, n_cycles]); ax.set_ylim([0, 1])
    plt.tight_layout()
    plt.savefig(RESULTS_DIR / "escape_mechanisms.png", dpi=150)
    plt.close()


def _plot_relapse_histogram(relapse_arr, n_cycles) -> None:
    fig, ax = plt.subplots(figsize=(9, 4))
    escaped = relapse_arr[relapse_arr < n_cycles]
    if len(escaped) > 0:
        ax.hist(escaped, bins=20, color="crimson", alpha=0.75, edgecolor="black")
    ax.set_xlabel("Therapy cycle of relapse")
    ax.set_ylabel("Number of simulation runs")
    ax.set_title(f"Time-to-Relapse Distribution\n"
                 f"({len(escaped)}/{len(relapse_arr)} runs relapsed within {n_cycles} cycles)")
    ax.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(RESULTS_DIR / "relapse_histogram.png", dpi=150)
    plt.close()


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    print("=== Advanced Modeling — Tumour Evolutionary Escape ===")
    print("NOTE: Reduce n_runs or moran_steps_per_cycle for a quick test.\n")

    df = run_moran_simulation(
        n_cycles=150,
        moran_steps_per_cycle=300,
        n_runs=30,
    )
    print(f"\nResults saved to: {RESULTS_DIR}")
