"""
config.py — Shared biological and computational constants for LUAD_Perceptron pipeline.

All modules import from here so that changing a single constant propagates everywhere.
"""

# =============================================================================
# BIOLOGICAL CONSTANTS
# =============================================================================

# Hill-equation kinetics (Phase 2)
HILL_COEFF_N        = 2.0      # Hill cooperativity exponent
K_ACTIVATION        = 40.0     # nM — half-maximal activation threshold (miR-210)
K_REPRESSION        = 40.0     # nM — half-maximal repression threshold (miR-486)
ALPHA_MAX           = 300.0    # nM/h — max Caspase-9 production rate
GAMMA_DEGRADATION   = 0.5      # 1/h — Caspase-9 degradation rate
LETHAL_THRESHOLD    = 150.0    # nM — Caspase-9 concentration triggering apoptosis

# Simulation time (Phase 2)
T_SPAN_HOURS        = 48       # simulation window in hours
T_EVAL_POINTS       = 5000     # ODE integration resolution

# Monte Carlo (Phase 2)
MONTE_CARLO_TRIALS  = 200      # parameter-perturbation trials
PARAM_NOISE_PCT     = 0.20     # ±20% uniform noise on all kinetic params

# Gillespie (Phase 2 — stochastic extension)
GILLESPIE_TRIALS    = 10_000   # number of SSA trajectories
GILLESPIE_T_END     = 48.0     # hours
CELL_VOLUME_LITRES  = 1e-12    # 1 pL — typical mammalian cell volume
AVOGADRO            = 6.022e23

# =============================================================================
# scRNA-seq GATE SEARCH (Phase 3)
# =============================================================================
EPCAM_GENE          = "EPCAM"             # canonical LUAD epithelial promoter
CXCL17_GENE         = "CXCL17"           # mucosal angiogenesis backup promoter
SRGN_GENE           = "SRGN"             # hematopoietic safety repressor

# Boolean-search threshold percentile
BOOL_THRESHOLD_PCT  = 95       # 95th-percentile expression → binary "ON"

# Soft-logic Hill parameters for continuous gate evaluation
SOFT_HILL_N         = 2.0      # Hill exponent for sigmoidal transfer function
SOFT_LETHAL_FRAC    = 0.5      # fraction of max output considered "lethal"

# Elite DE gene pool size fed to exhaustive search
ELITE_OVER_POOL     = 300      # top overexpressed genes
ELITE_UNDER_POOL    = 300      # top underexpressed (repressor candidates)

# =============================================================================
# RNA SENSOR DESIGN (Phase 4)
# =============================================================================
TARGET_DELTA_G      = -35.0    # kcal/mol — desired heterodimer binding energy
SIMULATED_ANNEALING_STEPS = 50_000
SA_TEMP_START       = 1.0
SA_TEMP_END         = 0.001
TOEHOLD_LENGTH      = 12       # nt — toehold single-stranded region
STEM_LENGTH         = 18       # nt — stem base-pairs
KOZAK_CORE          = "ACCAUGG"  # Adequate Kozak: A at -3, AUG start

# =============================================================================
# EVOLUTIONARY ESCAPE MODEL (Advanced Modeling)
# =============================================================================
TUMOR_INIT_SIZE     = 10_000   # initial simulated tumor population
MUTATION_RATE       = 1e-6     # per gene per division
EMT_FITNESS_COST    = 0.10     # fractional growth penalty for EMT transition
CIRCUIT_KILL_RATE   = 0.80     # fraction of targeted cells killed per cycle
MORAN_STEPS         = 50_000   # Moran process iterations

# =============================================================================
# METABOLIC BURDEN MODEL (Advanced Modeling)
# =============================================================================
TOTAL_RIBOSOMES     = 10_000   # discrete ribosome molecules per cell
RIBOSOME_KM         = 500.0    # nM — Michaelis constant for ribosome binding
N_SYNTHETIC_GENES   = 4        # EPCAM-sensor, CXCL17-sensor, SRGN-sensor, Casp9

# =============================================================================
# PAYLOAD SIZE (Phase 5)
# =============================================================================
MAX_AAV_CAPACITY_BP = 4_700    # bp — practical AAV9 capacity with ITRs
EPCAM_SENSOR_BP     = 120
CXCL17_SENSOR_BP    = 120
SRGN_REPRESSOR_BP   = 120
CASPASE9_CDS_BP     = 1_260
PROMOTER_BP         = 250
POLY_A_BP           = 250

# =============================================================================
# REPRODUCIBILITY
# =============================================================================
RANDOM_SEED         = 42
