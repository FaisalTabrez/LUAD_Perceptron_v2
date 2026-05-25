# CELL 00 [code] - 2067 chars
import subprocess, sys, os, time, warnings, json, random
import pathlib
from pathlib import Path
warnings.filterwarnings('ignore')

# GPU detection
import torch
GPU  = torch.cuda.is_available()
DEVICE = torch.device('cuda' if GPU else 'cpu')
if GPU:
    props = torch.cuda.get_device_properties(0)
    print(f"GPU  : {props.name}  VRAM={props.total_memory/1e9:.1f} GB")
else:
    print("WARNING: No GPU found. Use Runtime -> Change runtime type -> T4 GPU")
print(f"Torch device: {DEVICE}")

# JAX
os.environ['JAX_PLATFORMS'] = 'cuda' if GPU else 'cpu'
import jax, jax.numpy as jnp, jax.random as jr, jax.lax as lax
from jax import jit, vmap
from functools import partial
print(f"JAX  backend: {jax.default_backend()}  devices: {jax.devices()}")

# cuML (optional - GPU scikit-learn)
INSTALL_CUML = True   # set False to skip the 2-min install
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

# Standard libs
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

DATA_DIR    = Path('data');    DATA_DIR.mkdir(exist_ok=True)
RESULTS_DIR = Path('results'); RESULTS_DIR.mkdir(exist_ok=True)
MIRNA_PATH  = DATA_DIR / 'TCGA-LUAD.mirna.tsv'
H5AD_PATH   = DATA_DIR / 'LUAD.h5ad'
print("Setup complete.")
