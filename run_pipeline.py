"""
run_pipeline.py
===============
Master orchestrator for the LUAD Cellular Perceptron in silico pipeline.

Runs all five phases plus advanced modeling in order, with progress tracking,
timing, and a final consolidated report.

Usage
-----
    # Full pipeline (takes 30-90 min depending on hardware)
    python run_pipeline.py

    # Run specific phases only
    python run_pipeline.py --phases 1 2 5

    # Quick mode (reduced trials for rapid testing)
    python run_pipeline.py --quick

    # Skip data-intensive steps (Phase 3 requires LUAD.h5ad)
    python run_pipeline.py --skip 3

Pipeline Architecture
---------------------
    Phase 1 → Feature selection
      ├── L1 Lasso cross-validation (from L1_ML.py)
      └── Stability selection (NEW — Stabl-style)

    Phase 2 → Biophysical simulation
      ├── Deterministic ODE + Monte Carlo (from ode_sim.py, sim_monte_validation.py)
      └── Gillespie SSA stochastic simulation (NEW)

    Phase 3 → scRNA-seq gate search [requires LUAD.h5ad]
      ├── Boolean exhaustive search (from rl_agent_v5.py)
      └── Soft-logic continuous Hill search (NEW)

    Phase 4 → RNA sensor design (from rna_designer.py)

    Phase 5 → Toxicogenomics & payload analysis (NEW)

    Advanced → Evolutionary escape + Metabolic burden (NEW)
"""

import argparse
import sys
import time
from pathlib import Path
from datetime import datetime
import traceback

# ── Timing helper ────────────────────────────────────────────────────────────

class PhaseTimer:
    def __init__(self):
        self._pipeline_start = time.time()
        self._records: list[dict] = []

    def start(self, name: str) -> float:
        print(f"\n{'═'*70}")
        print(f"  STARTING: {name}")
        print(f"  Time    : {datetime.now().strftime('%H:%M:%S')}")
        print(f"{'═'*70}")
        return time.time()

    def end(self, name: str, t0: float, success: bool) -> None:
        elapsed = time.time() - t0
        status  = "✓ COMPLETE" if success else "✗ FAILED"
        print(f"\n  {status}: {name}  [{elapsed:.1f}s]")
        self._records.append({
            "phase":   name,
            "elapsed": round(elapsed, 1),
            "success": success,
        })

    def report(self) -> None:
        total = time.time() - self._pipeline_start
        print(f"\n{'═'*70}")
        print(f"  PIPELINE SUMMARY  (total: {total:.0f}s = {total/60:.1f} min)")
        print(f"{'═'*70}")
        for r in self._records:
            icon = "✓" if r["success"] else "✗"
            print(f"  {icon}  {r['phase']:50s}  {r['elapsed']:7.1f}s")
        n_ok   = sum(r["success"] for r in self._records)
        n_fail = len(self._records) - n_ok
        print(f"\n  Phases complete: {n_ok}/{len(self._records)} "
              f"({'ALL OK' if n_fail == 0 else f'{n_fail} FAILED'})")
        print(f"{'═'*70}")


def _check_data_files() -> dict[str, bool]:
    """Check which data files are present."""
    files = {
        "TCGA miRNA TSV":  Path("data/TCGA-LUAD.mirna.tsv").exists(),
        "scRNA-seq h5ad":  Path("data/LUAD.h5ad").exists(),
    }
    print("\n[Data check]")
    for name, present in files.items():
        print(f"  {'✓' if present else '✗'} {name}")
    return files


# ── Phase runners ─────────────────────────────────────────────────────────────

def run_phase1(quick: bool = False) -> None:
    """Feature selection: L1 Lasso + Stability Selection."""
    from phase1_feature_selection.preprocess import load_tcga_mirna
    from phase1_feature_selection.l1_baseline import run_cross_validation, run_bootstrap_stability
    from phase1_feature_selection.stability_selection import run_stability_selection

    X, y, _ = load_tcga_mirna("data/TCGA-LUAD.mirna.tsv")

    # Sub-phase 1a: L1 cross-validation
    print("\n[1a] L1 Lasso cross-validation …")
    cv_df = run_cross_validation(X, y, n_splits=5)
    print(f"     Mean AUC: {cv_df['roc_auc'].mean():.4f} ± {cv_df['roc_auc'].std():.4f}")

    # Sub-phase 1b: Bootstrap stability (reduced for quick mode)
    n_boot = 200 if quick else 1000
    print(f"\n[1b] Bootstrap stability ({n_boot} resamplings) …")
    stab_df = run_bootstrap_stability(X, y, n_bootstrap=n_boot)
    top = stab_df[stab_df["selection_pct"] >= 20.0].head(5)
    if len(top) > 0:
        print(f"     Stable biomarkers (>=20% frequency):")
        for _, row in top.reset_index(drop=True).iterrows():
            feat = str(row["feature"]) if "feature" in top.columns else str(row.iloc[0])
            pct  = float(row["selection_pct"]) if "selection_pct" in top.columns else float(row.iloc[2])
            print(f"       {feat:25s}  {pct:.1f}%")
    else:
        print("     No biomarkers exceeded 20% selection frequency.")

    # Sub-phase 1c: Stabl-style stability selection (skip in quick mode)
    if not quick:
        print("\n[1c] Stabl-style stability selection …")
        stab2_df = run_stability_selection(X, y)
        stable = stab2_df[stab2_df["stable"]]
        print(f"     Confirmed stable biomarkers: {len(stable)}")
    else:
        print("\n[1c] Stabl-style stability selection — skipped (quick mode)")


def run_phase2(quick: bool = False) -> None:
    """Biophysical simulation: deterministic ODE + Gillespie SSA."""
    from phase2_biophysical_simulation.ode_deterministic import (
        run_deterministic_comparison, run_monte_carlo
    )
    from phase2_biophysical_simulation.gillespie_stochastic import run_gillespie_analysis

    print("\n[2a] Deterministic ODE simulation …")
    ode_result = run_deterministic_comparison()

    n_mc = 50 if quick else 200
    print(f"\n[2b] Monte Carlo robustness ({n_mc} trials) …")
    mc_df = run_monte_carlo(n_trials=n_mc)
    robustness = mc_df["robust"].mean() * 100
    print(f"     Robustness: {robustness:.1f}%")

    n_gillespie = 500 if quick else 10_000
    print(f"\n[2c] Gillespie SSA stochastic simulation ({n_gillespie:,} trajectories per cell type) …")
    healthy_res = run_gillespie_analysis("healthy", n_trials=n_gillespie)
    cancer_res  = run_gillespie_analysis("cancer",  n_trials=n_gillespie)
    print(f"     Healthy cell P(lethal crossing): {healthy_res['p_lethal']:.4%}")
    print(f"     Cancer  cell P(lethal crossing): {cancer_res['p_lethal']:.4%}")


def run_phase3(quick: bool = False) -> None:
    """scRNA-seq gate search: Boolean exhaustive + soft-logic."""
    from phase3_scrnaseq_gate_search.sc_preprocessing import load_sc_data, get_expression_matrix
    from phase3_scrnaseq_gate_search.boolean_exhaustive import run_boolean_search, _compute_de_pools
    from phase3_scrnaseq_gate_search.soft_logic_search import run_soft_logic_search

    adata, labels = load_sc_data("data/LUAD.h5ad")
    expr = get_expression_matrix(adata)
    over_pool, under_pool = _compute_de_pools(expr, labels)

    print("\n[3a] Boolean exhaustive gate search …")
    bool_df = run_boolean_search(expr, labels, over_pool, under_pool)

    max_combos = 5_000 if quick else 200_000
    print(f"\n[3b] Soft-logic (continuous Hill) gate search ({max_combos:,} combos) …")
    soft_df = run_soft_logic_search(
        expr, labels, over_pool, under_pool, max_combos=max_combos
    )

    # Compare top gates
    print(f"\n  Boolean best : {bool_df.iloc[0]['promoter1']} OR "
          f"{bool_df.iloc[0]['promoter2']} AND NOT {bool_df.iloc[0]['repressor']}")
    print(f"  Soft   best : {soft_df.iloc[0]['promoter1']} OR "
          f"{soft_df.iloc[0]['promoter2']} AND NOT {soft_df.iloc[0]['repressor']}")


def run_phase4() -> None:
    """RNA toehold switch design."""
    from phase4_rna_sensor_design.toehold_designer import build_toehold_sensor

    # EPCAM trigger fragment (from manuscript)
    trigger = "AUGGCCUACGGAUCGCUAAA"
    print(f"\n[4] Designing toehold switch for EPCAM trigger: {trigger}")
    design = build_toehold_sensor(
        trigger_fragment=trigger,
        n_steps=5_000,   # short run for pipeline; use full 50k for publication
    )
    print(f"     Best ΔG(heterodimer): {design.dG_heterodimer:+.2f} kcal/mol")
    print(f"     Sensor: {design.sensor_seq}")


def run_phase5() -> None:
    """Toxicogenomics and payload analysis."""
    from phase5_toxicogenomics.payload_analysis import (
        compute_payload_footprint, model_dual_vector_cotransfection, gtex_tissue_audit_summary
    )
    payload = compute_payload_footprint()
    if not payload["fits_single_aav"]:
        model_dual_vector_cotransfection()
    gtex_tissue_audit_summary()


def run_advanced(quick: bool = False) -> None:
    """Advanced modeling: evolutionary escape + metabolic burden."""
    from advanced_modeling.evolutionary_escape import run_moran_simulation
    from advanced_modeling.metabolic_burden import run_burden_sweep

    n_runs   = 10 if quick else 30
    n_cycles = 50 if quick else 150

    print(f"\n[Adv-A] Evolutionary escape simulation ({n_runs} runs × {n_cycles} cycles) …")
    evo_df = run_moran_simulation(
        n_cycles=n_cycles,
        moran_steps_per_cycle=100 if quick else 300,
        n_runs=n_runs,
    )

    print(f"\n[Adv-B] Metabolic burden sweep …")
    burden_df = run_burden_sweep()


# ── Consolidated report ───────────────────────────────────────────────────────

def write_consolidated_report(output_path: Path = Path("results/PIPELINE_REPORT.md")) -> None:
    """
    Write a Markdown summary of all results directories and key outputs.
    """
    output_path.parent.mkdir(parents=True, exist_ok=True)
    result_dirs = sorted(Path("results").glob("*"))

    lines = [
        "# LUAD Cellular Perceptron — Pipeline Report",
        f"Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}",
        "",
        "## Pipeline Structure",
        "| Phase | Module | Key Output |",
        "|-------|--------|------------|",
        "| 1a | L1 Lasso CV | ROC-AUC, bootstrap violin |",
        "| 1b | Stability Selection | Stabl selection-frequency paths |",
        "| 2a | Deterministic ODE | Cancer vs. healthy trajectories |",
        "| 2b | Monte Carlo | Robustness score |",
        "| 2c | Gillespie SSA | P(false-positive lethal) |",
        "| 3a | Boolean Gate Search | Global optimal 3-input gate |",
        "| 3b | Soft-Logic Search | Continuous Hill gate ranking |",
        "| 4  | Toehold Designer | Sensor sequence + ΔG thermodynamics |",
        "| 5  | Payload & GTEx | Payload audit, co-transfection model |",
        "| Adv-A | Evolutionary Escape | Moran process relapse curves |",
        "| Adv-B | Metabolic Burden | Ribosome competition sweep |",
        "",
        "## Results Directories",
    ]

    for d in result_dirs:
        files = list(d.glob("*"))
        lines.append(f"\n### {d.name}")
        for f in sorted(files):
            lines.append(f"- `{f.name}`")

    lines += [
        "",
        "## Critical Review Compliance",
        "",
        "| Critique | Addressed By | Status |",
        "|----------|-------------|--------|",
        "| L1 instability / multicollinearity | `stability_selection.py` (Stabl-style) | ✓ |",
        "| Deterministic ODEs miss noise | `gillespie_stochastic.py` (10k SSA runs) | ✓ |",
        "| Boolean discretization artifacts | `soft_logic_search.py` (Hill sigmoid) | ✓ |",
        "| ViennaRNA on truncated fragments only | `toehold_designer.py` target-aware note | ⚠ Partial |",
        "| No payload size analysis | `payload_analysis.py` AAV audit | ✓ |",
        "| No evolutionary escape model | `evolutionary_escape.py` Moran process | ✓ |",
        "| No metabolic burden model | `metabolic_burden.py` ribosome ODE | ✓ |",
        "",
        "> ⚠ Partial: Full-transcript accessibility requires NUPACK installation.",
        "> See `toehold_designer.py` → `TARGET_AWARE_NOTE` for workflow.",
    ]

    output_path.write_text("\n".join(lines), encoding="utf-8")
    print(f"\n  Report written to: {output_path}")


# ── Main entry-point ──────────────────────────────────────────────────────────

def main() -> None:
    parser = argparse.ArgumentParser(
        description="LUAD Cellular Perceptron — Full In Silico Pipeline"
    )
    parser.add_argument(
        "--phases", nargs="+", type=int,
        choices=[1, 2, 3, 4, 5, 6],
        help="Run only these phases (6 = advanced). Default: all.",
    )
    parser.add_argument(
        "--skip", nargs="+", type=int, default=[],
        help="Skip these phase numbers.",
    )
    parser.add_argument(
        "--quick", action="store_true",
        help="Reduced trials for fast testing (not for publication).",
    )
    args = parser.parse_args()

    timer = PhaseTimer()
    data_files = _check_data_files()

    # Build phase execution list
    all_phases = {
        1: ("Phase 1 — Feature Selection",        run_phase1,   {"quick": args.quick}),
        2: ("Phase 2 — Biophysical Simulation",   run_phase2,   {"quick": args.quick}),
        3: ("Phase 3 — scRNA-seq Gate Search",    run_phase3,   {"quick": args.quick}),
        4: ("Phase 4 — RNA Sensor Design",        run_phase4,   {}),
        5: ("Phase 5 — Toxicogenomics & Payload", run_phase5,   {}),
        6: ("Advanced — Evolutionary + Burden",   run_advanced, {"quick": args.quick}),
    }

    requested = args.phases if args.phases else list(all_phases.keys())
    requested = [p for p in requested if p not in args.skip]

    # Phase 3 requires h5ad
    if 3 in requested and not data_files["scRNA-seq h5ad"]:
        print("\n  ⚠ Phase 3 requires LUAD.h5ad in data/. Phase 3 will be skipped.")
        print("    Download from: https://cellxgene.cziscience.com/ (LUAD dataset)")
        requested.remove(3)

    # Phase 1 requires miRNA TSV
    if 1 in requested and not data_files["TCGA miRNA TSV"]:
        print("\n  ⚠ Phase 1 requires TCGA-LUAD.mirna.tsv in data/. Phase 1 will be skipped.")
        print("    Download from: https://portal.gdc.cancer.gov/ (TCGA-LUAD miRNA pipeline)")
        requested.remove(1)

    print(f"\n  Phases to run: {requested}")
    if args.quick:
        print("  ⚡ Quick mode active — reduced trials")

    # Execute
    for phase_num in requested:
        name, fn, kwargs = all_phases[phase_num]
        t0 = timer.start(name)
        try:
            fn(**kwargs)
            timer.end(name, t0, success=True)
        except Exception as exc:
            print(f"\n  ERROR in {name}:")
            traceback.print_exc()
            timer.end(name, t0, success=False)

    write_consolidated_report()
    timer.report()


if __name__ == "__main__":
    main()
