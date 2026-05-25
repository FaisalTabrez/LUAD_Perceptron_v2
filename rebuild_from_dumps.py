import json
import sys
from pathlib import Path

sys.stdout.reconfigure(encoding='utf-8')

# 1. Provide the string literals for Setup and Data upload
# (This matches what was implemented previously to avoid the buggy original cells 00, 01, 02)
setup_src = '''\
# ══════════════════════════════════════════════════════════════════════
# CELL 0 — Environment Setup: Install packages, imports, GPU, constants
# ══════════════════════════════════════════════════════════════════════
import subprocess, sys

# Install packages
subprocess.run(['pip', 'install', '-q',
    'viennaRNA', 'numpy', 'pandas', 'scipy', 'matplotlib',
    'seaborn', 'scikit-learn', 'scanpy', 'anndata',
    'shap', 'GEOparse', 'lifelines', 'plotly>=5.18'], check=False)

import os, time, warnings, json, random
import pathlib
from pathlib import Path
warnings.filterwarnings('ignore')

# ── GPU detection ──
import torch
GPU    = torch.cuda.is_available()
DEVICE = torch.device('cuda' if GPU else 'cpu')
if GPU:
    props = torch.cuda.get_device_properties(0)
    print(f"GPU  : {props.name}  VRAM={props.total_memory/1e9:.1f} GB")
else:
    print("WARNING: No GPU found. Use Runtime -> Change runtime type -> T4 GPU")
print(f"Torch device: {DEVICE}")

# ── JAX ──
os.environ['JAX_PLATFORMS'] = 'cuda' if GPU else 'cpu'
import jax, jax.numpy as jnp, jax.random as jr, jax.lax as lax
from jax import jit, vmap
from functools import partial
print(f"JAX  backend: {jax.default_backend()}  devices: {jax.devices()}")

# ── cuML (optional) ──
INSTALL_CUML = True
CUML = False
if INSTALL_CUML and GPU:
    print("Installing cuML (~2 min)...")
    r = subprocess.run(['pip','install','-q',
                        '--extra-index-url=https://pypi.nvidia.com','cuml-cu12'],
                       capture_output=True, text=True)
    try:
        import cuml; CUML = True; print(f"cuML {cuml.__version__} ready")
    except ImportError:
        print("cuML install failed - Phase 1 uses sklearn CPU fallback")
if not CUML:
    print("cuML not available - Phase 1 uses sklearn")

# ── Standard libs ──
import numpy as np, pandas as pd, scipy, seaborn as sns
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
from scipy.integrate import solve_ivp
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import (roc_auc_score, roc_curve, auc,
    recall_score, f1_score, accuracy_score, confusion_matrix)
from sklearn.utils import resample
import scanpy as sc, scipy.sparse

# ── Paths ──
DATA_DIR    = Path('data');    DATA_DIR.mkdir(exist_ok=True)
RESULTS_DIR = Path('results'); RESULTS_DIR.mkdir(exist_ok=True)
MIRNA_PATH  = DATA_DIR / 'TCGA-LUAD.mirna.tsv'
H5AD_PATH   = DATA_DIR / 'LUAD.h5ad'

# ── Biological constants ──
HILL_N     = 2.0
K_ACT      = 40.0    # nM
K_REP      = 40.0    # nM
ALPHA_MAX  = 300.0   # nM/h
GAMMA      = 0.5     # 1/h
LETHAL_NM  = 150.0   # nM
T_END      = 48.0    # hours
T_POINTS   = 5000
MC_TRIALS  = 200
NOISE_PCT  = 0.20
CELL_VOL   = 1e-12   # litres
AVOGADRO   = 6.022e23
MOL_PER_NM = CELL_VOL * AVOGADRO * 1e-9
G_TRIALS   = 10_000
G_T_END    = 48.0
BOOL_PCT   = 95
ELITE_OVER = 300
ELITE_UNDER= 300
TARGET_DG  = -35.0
SA_STEPS   = 50_000
TOEHOLD_LEN= 12
STEM_LEN   = 18
KOZAK      = "ACCAUG"
RNA_BASES  = list("AUGC")
TUMOR_N0   = 10_000
MU_RATE    = 1e-14
EMT_COST   = 0.10
KILL_RATE  = 0.80
TOTAL_RIB  = 10_000
RIB_KM     = 500.0
MAX_AAV_BP = 4_700
SEED       = 42

C_MIR210 = 120.0; C_MIR486 = 8.0
H_MIR210 = 15.0;  H_MIR486 = 95.0

def nM_to_mol(nM): return max(1, round(nM*1e-9*CELL_VOL*AVOGADRO))
LETHAL_MOL = nM_to_mol(LETHAL_NM)

def hill_a(x,K=K_ACT,n=HILL_N): return x**n/(K**n+x**n)
def hill_r(x,K=K_REP,n=HILL_N): return K**n/(K**n+x**n)

@jit
def jhill_a(x,K=float(K_ACT),n=float(HILL_N)): return x**n/(K**n+x**n)
@jit
def jhill_r(x,K=float(K_REP),n=float(HILL_N)): return K**n/(K**n+x**n)

print(f"Setup complete. Lethal threshold: {LETHAL_NM} nM = {LETHAL_MOL} molecules")
'''

data_upload_src = '''\
# ══════════════════════════════════════════════════════════════════════
# CELL 1 — Data Upload
# Upload TCGA-LUAD.mirna.tsv and LUAD.h5ad to the 'data/' directory.
# ══════════════════════════════════════════════════════════════════════
from google.colab import files
print("Upload TCGA-LUAD.mirna.tsv then LUAD.h5ad")
uploaded = files.upload()
for name, data in uploaded.items():
    dest = DATA_DIR / name
    dest.write_bytes(data)
    print(f"  Saved {name} -> {dest}")

print(f"miRNA TSV : {'FOUND' if MIRNA_PATH.exists() else 'MISSING'}")
print(f"scRNA h5ad: {'FOUND' if H5AD_PATH.exists()  else 'MISSING'}")
'''

# 2. Helpers to read cell dumps
def dump_text(idx):
    # Removes the auto-generated "# CELL XX [code] - YYYY chars" first line
    path = Path(f'cell_dump/cell_{idx:02d}.py')
    lines = path.read_text(encoding='utf-8').split('\n')
    if lines and lines[0].startswith('# CELL '):
        lines = lines[1:]
    return '\n'.join(lines).strip()

def fix_report_cell(text):
    text = text.replace(
        "cv_df_r      = globals().get('cv_df')      if globals().get('cv_df') is None else load_csv('p1_cv_metrics.csv')",
        "cv_df_r      = globals().get('cv_df')      if globals().get('cv_df') is not None else load_csv('p1_cv_metrics.csv')"
    )
    text = text.replace(
        "boot_df_r    = globals().get('stab_df')    if globals().get('stab_df') is None else load_csv('p1_bootstrap.csv')",
        "boot_df_r    = globals().get('stab_df')    if globals().get('stab_df') is not None else load_csv('p1_bootstrap.csv')"
    )
    text = text.replace(
        "stab_df_r    = globals().get('stable_df')  if globals().get('stable_df') is None else load_csv('p1_stability.csv')",
        "stab_df_r    = globals().get('stable_df')  if globals().get('stable_df') is not None else load_csv('p1_stability.csv')"
    )
    text = text.replace(
        "bool_df_r    = globals().get('bool_df')    if globals().get('bool_df') is None else load_csv('p3a_boolean_gates.csv')",
        "bool_df_r    = globals().get('bool_df')    if globals().get('bool_df') is not None else load_csv('p3a_boolean_gates.csv')"
    )
    text = text.replace(
        "soft_df_r    = globals().get('soft_df')    if globals().get('soft_df') is None else load_csv('p3b_soft_logic_gates.csv')",
        "soft_df_r    = globals().get('soft_df')    if globals().get('soft_df') is not None else load_csv('p3b_soft_logic_gates.csv')"
    )
    text = text.replace(
        "toehold_r    = globals().get('toehold')    if globals().get('toehold') is None else load_json('p4_toehold.json')",
        "toehold_r    = globals().get('toehold')    if globals().get('toehold') is not None else load_json('p4_toehold.json')"
    )
    text = text.replace(
        "gtex_df_r    = globals().get('gtex_df')    if globals().get('gtex_df') is None else load_csv('p5_gtex.csv')",
        "gtex_df_r    = globals().get('gtex_df')    if globals().get('gtex_df') is not None else load_csv('p5_gtex.csv')"
    )
    text = text.replace(
        "relapse_df_r = globals().get('relapse_df') if globals().get('relapse_df') is None else load_csv('adva_relapse.csv')",
        "relapse_df_r = globals().get('relapse_df') if globals().get('relapse_df') is not None else load_csv('adva_relapse.csv')"
    )
    text = text.replace(
        "burden_df_r  = globals().get('burden_df')  if globals().get('burden_df') is None else load_csv('advb_burden.csv')",
        "burden_df_r  = globals().get('burden_df')  if globals().get('burden_df') is not None else load_csv('advb_burden.csv')"
    )
    
    report_preamble = '''\
# ══════════════════════════════════════════════════════════════════════
# FINAL INTERACTIVE REPORT GENERATION (WITH FULL CLINICAL INTEGRATION)
# Collects all pipeline results from in-memory globals (preferred) or
# from saved CSVs/JSONs (fallback for resumed sessions).
# ══════════════════════════════════════════════════════════════════════
# ── Collect live pipeline variables for the report ──
_p_lethal_h = globals().get('ph', None)
_p_lethal_c = globals().get('pc', None)
_n_cyc      = globals().get('N_CYC', 150)
_min_ther   = globals().get('min_ther', None)
_auc_ext    = globals().get('auc_ext', None)
_gse_used   = globals().get('gse_used', None)
_toehold    = {'sensor':   globals().get('best_seq',''),
               'full_switch': globals().get('full_switch_rna',''),
               'trigger':  globals().get('TRIGGER',''),
               'dG_hetero':globals().get('best_dG', 0.0),
               'dG_homo':  globals().get('dG_homo', 0.0),
               'n_chains': globals().get('N_CHAINS', 32),
               'kozak':    globals().get('KOZAK','ACCAUG')} if globals().get('best_seq') else None

'''
    # Swap out the current beginning with the preamble
    text = text.replace('# ════════════════════════════════════════════════════════════════════════════\n# FINAL INTERACTIVE REPORT GENERATION (WITH FULL CLINICAL INTEGRATION)\n# ════════════════════════════════════════════════════════════════════════════\n', report_preamble)

    text = text.replace(
        "p_lethal_h_r = globals().get('ph', 0.0)",
        "p_lethal_h_r = _p_lethal_h if _p_lethal_h is not None else globals().get('ph', 0.0)"
    )
    text = text.replace(
        "p_lethal_c_r = globals().get('pc', 0.0)",
        "p_lethal_c_r = _p_lethal_c if _p_lethal_c is not None else globals().get('pc', 0.0)"
    )
    text = text.replace(
        "toehold_r    = globals().get('toehold')    if globals().get('toehold') is not None else load_json('p4_toehold.json')",
        "toehold_r    = _toehold if _toehold else (globals().get('toehold') if globals().get('toehold') is not None else load_json('p4_toehold.json'))"
    )
    return text

# Map each cell's text
c_phase1 = dump_text(3) + "\n\n" + dump_text(4) + "\n\n" + dump_text(5) + "\n\n" + dump_text(6)
c_phase2 = dump_text(7) + "\n\n" + dump_text(8) + "\n\n" + dump_text(9)
c_phase3_setup = dump_text(11)

c_phase3a = "# CELL 4A — Phase 3A: Boolean Gate Exhaustive Search\\n" + dump_text(12)
c_phase3b = "# CELL 4B — Phase 3B: Soft-logic (Continuous Hill) Gate Search\\n" + dump_text(13)
c_phase3c = "# CELL 4C — Phase 3: Cleanup & Analysis (False-Positives & Head-to-Head)\\n" + dump_text(10) + "\n\n" + dump_text(15) + "\n\n" + dump_text(14)

c_phase4 = dump_text(16) + "\n\n" + dump_text(17) + "\n\n" + dump_text(18) + "\n\n" + dump_text(19) + "\n\n" + dump_text(20)
c_phase5 = dump_text(21)
c_adv = dump_text(22) + "\n\n" + dump_text(23)
c_report = fix_report_cell(dump_text(24))

def make_code_cell(source):
    # CRITICAL: add \n to each line so juptyer parses it accurately
    lines = source.split('\n')
    return {
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": [line + '\n' for line in lines[:-1]] + [lines[-1]] if lines else []
    }

def make_md_cell(source):
    lines = source.split('\n')
    return {
        "cell_type": "markdown",
        "metadata": {},
        "source": [line + '\n' for line in lines[:-1]] + [lines[-1]] if lines else []
    }

new_cells = [
    make_md_cell("# LUAD Cellular Perceptron — GPU-Accelerated Pipeline\n\n**Run cells sequentially.**"),
    make_code_cell(setup_src),
    make_code_cell(data_upload_src),
    make_code_cell(c_phase1),
    make_code_cell(c_phase2),
    make_code_cell(c_phase3_setup),
    make_code_cell(c_phase3a),
    make_code_cell(c_phase3b),
    make_code_cell(c_phase3c),
    make_code_cell(c_phase4),
    make_code_cell(c_phase5),
    make_code_cell(c_adv),
    make_code_cell(c_report)
]

new_nb = {
    "nbformat": 4,
    "nbformat_minor": 5,
    "metadata": {
        "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
        "language_info": {"name": "python", "version": "3.10.0"}
    },
    "cells": new_cells
}

with open('LUAD_Perceptron_Colab_GPU_Recs_v3.ipynb', 'w', encoding='utf-8') as f:
    json.dump(new_nb, f, indent=1, ensure_ascii=False)

print(f"Rebuilt notebook with {len(new_cells)} cells successfully.")
