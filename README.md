# LUAD Cellular Perceptron — In Silico Pipeline

A fully restructured, modular in silico pipeline for the design and validation of a multi-layer cellular perceptron targeting Lung Adenocarcinoma (LUAD).

---

## Project Overview

This pipeline translates a 5-phase computational strategy — from miRNA biomarker discovery through RNA sensor design and toxicogenomics — into clean, independently runnable modules. Two advanced theoretical modeling modules address critiques raised in the peer review of the original manuscript.

The project supersedes the original flat-file structure (`L1_ML.py`, `rl_agent_v5.py`, `ode_sim.py`, etc.) with a phase-organised, importable package layout.

---

## Repository Structure

```
LUAD_Perceptron/
│
├── config.py                                    ← Shared constants (edit here, not in scripts)
├── run_pipeline.py                              ← Master orchestrator
│
├── data/                                        ← Place raw data files here
│   ├── TCGA-LUAD.mirna.tsv                     ← TCGA miRNA expression matrix
│   └── LUAD.h5ad                               ← Single-cell AnnData (Phase 3)
│
├── results/                                     ← All outputs written here (auto-created)
│
├── phase1_feature_selection/
│   ├── preprocess.py                           ← TCGA label derivation & quality filter
│   ├── l1_baseline.py                          ← L1 Lasso CV + bootstrap stability
│   └── stability_selection.py                 ← [NEW] Stabl-style stability selection
│
├── phase2_biophysical_simulation/
│   ├── ode_deterministic.py                   ← Hill ODE + Monte Carlo robustness
│   └── gillespie_stochastic.py               ← [NEW] Gillespie SSA (10,000 trajectories)
│
├── phase3_scrnaseq_gate_search/
│   ├── sc_preprocessing.py                    ← AnnData loading & binary labelling
│   ├── boolean_exhaustive.py                  ← Vectorised 3-input exhaustive search
│   └── soft_logic_search.py                  ← [NEW] Continuous Hill-function gate search
│
├── phase4_rna_sensor_design/
│   └── toehold_designer.py                   ← Simulated annealing + Kozak engineering
│
├── phase5_toxicogenomics/
│   └── payload_analysis.py                   ← [NEW] AAV payload audit + co-transfection model
│
└── advanced_modeling/
    ├── evolutionary_escape.py               ← [NEW] Moran process tumour escape simulation
    └── metabolic_burden.py                 ← [NEW] Ribosome competition ODE model
```

---

## Mapping: Old Files → New Modules

| Original file | New module(s) | Change |
|---|---|---|
| `find_signi_mirna.py` | `phase1_feature_selection/preprocess.py` | Consolidated |
| `clinical-mirna-merge.py` | `phase1_feature_selection/preprocess.py` | Consolidated |
| `L1_ML.py` | `phase1_feature_selection/l1_baseline.py` | Refactored |
| *(none)* | `phase1_feature_selection/stability_selection.py` | **NEW** |
| `ode_sim.py` | `phase2_biophysical_simulation/ode_deterministic.py` | Refactored |
| `sim_monte_validation.py` | `phase2_biophysical_simulation/ode_deterministic.py` | Consolidated |
| *(none)* | `phase2_biophysical_simulation/gillespie_stochastic.py` | **NEW** |
| `sc_check.py` | `phase3_scrnaseq_gate_search/sc_preprocessing.py` | Consolidated |
| `sc_train.py` | `phase3_scrnaseq_gate_search/sc_preprocessing.py` | Consolidated |
| `rl_agent_v5.py` | `phase3_scrnaseq_gate_search/boolean_exhaustive.py` | Refactored |
| `rl_agent.py` … `rl_afgent_v3.py` `rl_agebt_v4.py` | *(superseded)* | Deprecated |
| *(none)* | `phase3_scrnaseq_gate_search/soft_logic_search.py` | **NEW** |
| `rna_designer.py` | `phase4_rna_sensor_design/toehold_designer.py` | Refactored |
| *(none)* | `phase5_toxicogenomics/payload_analysis.py` | **NEW** |
| *(none)* | `advanced_modeling/evolutionary_escape.py` | **NEW** |
| *(none)* | `advanced_modeling/metabolic_burden.py` | **NEW** |

---

## Critical Review Compliance

Each new module directly addresses a specific critique from the peer review:

| Critique | Module | Method |
|---|---|---|
| L1 Lasso is unstable under multicollinearity | `stability_selection.py` | Stabl-style noise injection + subsampling |
| Deterministic ODEs miss single-cell noise | `gillespie_stochastic.py` | Gillespie SSA, 10,000 trajectories |
| Boolean gate discretisation ignores sigmoidal biology | `soft_logic_search.py` | Continuous Hill transfer functions |
| ViennaRNA only on 30-nt fragment, not full transcript | `toehold_designer.py` | Target-aware notes + NUPACK workflow |
| No payload size / delivery constraint analysis | `payload_analysis.py` | AAV footprint + Poisson co-transfection |
| No evolutionary escape modelling | `evolutionary_escape.py` | Moran process, 3 escape mechanisms |
| No metabolic burden / retroactivity modelling | `metabolic_burden.py` | Conserved ribosome ODE system |

---

## Quick Start

### 1. Install dependencies

```bash
pip install numpy pandas scipy matplotlib seaborn scikit-learn scanpy anndata
```

Optional (for real RNA thermodynamics in Phase 4):
```bash
conda install -c bioconda viennarna    # or:
pip install ViennaRNA
pip install nupack                     # for full-transcript analysis
```

### 2. Place data files

```
data/TCGA-LUAD.mirna.tsv    ← from GDC portal (TCGA-LUAD miRNA pipeline)
data/LUAD.h5ad              ← from CellxGene (LUAD single-cell dataset)
```

### 3. Run the full pipeline

```bash
# Full pipeline
python run_pipeline.py

# Quick test mode (reduced trials)
python run_pipeline.py --quick

# Specific phases only
python run_pipeline.py --phases 1 2 5

# Skip Phase 3 (if no h5ad file)
python run_pipeline.py --skip 3
```

### 4. Run individual modules

```bash
python -m phase1_feature_selection.l1_baseline
python -m phase1_feature_selection.stability_selection
python -m phase2_biophysical_simulation.ode_deterministic
python -m phase2_biophysical_simulation.gillespie_stochastic
python -m phase3_scrnaseq_gate_search.boolean_exhaustive
python -m phase3_scrnaseq_gate_search.soft_logic_search
python -m phase4_rna_sensor_design.toehold_designer --target AUGGCCUACGGAUCGCUAAA
python -m phase5_toxicogenomics.payload_analysis
python -m advanced_modeling.evolutionary_escape
python -m advanced_modeling.metabolic_burden
```

---

## Global Configuration

All biological and computational constants live in `config.py`. Edit once, propagate everywhere:

```python
# Key constants
LETHAL_THRESHOLD    = 150.0    # nM — Caspase-9 apoptosis trigger
HILL_COEFF_N        = 2.0      # Hill cooperativity
GILLESPIE_TRIALS    = 10_000   # SSA trajectory count
TOTAL_RIBOSOMES     = 10_000   # cells' ribosome pool for burden model
MUTATION_RATE       = 1e-6     # per gene per division (escape model)
```

---

## Output Structure

All results are written to `results/`, organised by phase:

```
results/
├── phase1_l1_baseline/          ← ROC curve, confusion matrix, bootstrap violin
├── phase1_stability/            ← Stability paths, selection frequencies
├── phase2_ode/                  ← ODE trajectories, Monte Carlo distributions
├── phase2_gillespie/            ← SSA trajectories, peak histograms
├── phase3_boolean/              ← Gate rankings CSV
├── phase3_soft_logic/           ← Soft-logic rankings + Caspase-9 distributions
├── phase4_rna_design/           ← Toehold design JSON, SA convergence plot
├── phase5_toxicogenomics/       ← Payload bar chart, GTEx audit, co-transfection plot
├── advanced_evolutionary_escape/← Survival curves, escape mechanism dynamics
├── advanced_metabolic_burden/   ← Burden sweep, protein trajectories
└── PIPELINE_REPORT.md           ← Auto-generated consolidated summary
```

---

## Known Limitations & Roadmap

1. **Full-transcript RNA accessibility** — Phase 4 currently uses a heuristic energy estimator. Replace `_heuristic_energy()` in `toehold_designer.py` with real `RNAcofold` calls and integrate NUPACK partition function analysis across the full EPCAM transcript.

2. **Gillespie scale** — The hand-coded SSA in `gillespie_stochastic.py` is interpretable but slow for 10,000 trajectories. For production use, replace with `GillesPy2` (`pip install gillespy2`) by calling `gillespy2.solvers.NumPySSASolver`.

3. **GTEx cross-tissue data** — `phase5_toxicogenomics/payload_analysis.py` uses a manually curated tissue table. Automate by querying the GTEx API at `https://gtexportal.org/api/v2/expression` for EPCAM, CXCL17, SRGN.

4. **Dual-vector system** — If payload exceeds AAV capacity after design iteration, the Poisson co-transfection model in `payload_analysis.py` provides the mathematical justification for a split-vector approach.
