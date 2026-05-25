# CELL 02 [code] - 1485 chars
# Biological constants
HILL_N         = 2.0
K_ACT          = 40.0    # nM
K_REP          = 40.0    # nM
ALPHA_MAX      = 300.0   # nM/h
GAMMA          = 0.5     # 1/h
LETHAL_NM      = 150.0   # nM
T_END          = 48.0    # hours
T_POINTS       = 5000
MC_TRIALS      = 200
NOISE_PCT      = 0.20
CELL_VOL       = 1e-12   # litres
AVOGADRO       = 6.022e23
MOL_PER_NM     = CELL_VOL * AVOGADRO * 1e-9
G_TRIALS       = 10_000
G_T_END        = 48.0
BOOL_PCT       = 95
ELITE_OVER     = 300
ELITE_UNDER    = 300
TARGET_DG      = -35.0
SA_STEPS       = 50_000
TOEHOLD_LEN    = 12
STEM_LEN       = 18
KOZAK          = "ACCAUG"
RNA_BASES      = list("AUGC")
TUMOR_N0       = 10_000
MU_RATE        = 1e-14    # Dual degron: P(DHFR mut) x P(FKBP mut) = 1e-7 x 1e-7
EMT_COST       = 0.10
KILL_RATE      = 0.80
TOTAL_RIB      = 10_000
RIB_KM         = 500.0
MAX_AAV_BP     = 4_700
SEED           = 42

# miRNA reference concentrations
C_MIR210 = 120.0; C_MIR486 = 8.0
H_MIR210 = 15.0;  H_MIR486 = 95.0

def nM_to_mol(nM): return max(1, round(nM*1e-9*CELL_VOL*AVOGADRO))
LETHAL_MOL = nM_to_mol(LETHAL_NM)

# Numpy hill functions
def hill_a(x,K=K_ACT,n=HILL_N): return x**n/(K**n+x**n)
def hill_r(x,K=K_REP,n=HILL_N): return K**n/(K**n+x**n)

# JAX hill functions
@jit
def jhill_a(x,K=float(K_ACT),n=float(HILL_N)): return x**n/(K**n+x**n)
@jit
def jhill_r(x,K=float(K_REP),n=float(HILL_N)): return K**n/(K**n+x**n)

print(f"Config ready. Lethal threshold: {LETHAL_NM} nM = {LETHAL_MOL} molecules")
