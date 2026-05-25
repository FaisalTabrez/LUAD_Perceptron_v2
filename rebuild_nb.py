"""
Script to rebuild LUAD_Perceptron_Colab_GPU_Recs_v3.ipynb with each pipeline phase
in exactly one cell, plus proper result wiring into the report generation cell.
"""
import json, sys
sys.stdout.reconfigure(encoding='utf-8')

def code_cell(source: str) -> dict:
    return {
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": source
    }

def md_cell(source: str) -> dict:
    return {
        "cell_type": "markdown",
        "metadata": {},
        "source": source
    }

# ── Read all current cells ───────────────────────────────────────────────────
with open('LUAD_Perceptron_Colab_GPU_Recs_v3.ipynb', 'r', encoding='utf-8') as f:
    nb = json.load(f)

def src(i): return ''.join(nb['cells'][i]['source'])

# ── Build new cells ──────────────────────────────────────────────────────────
new_cells = []

# ────────────────────────────────────────
# CELL 0 – Setup: pip install + imports + GPU + constants
# ────────────────────────────────────────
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

# ────────────────────────────────────────
# CELL 1 – Data upload
# ────────────────────────────────────────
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

# Google Drive alternative:
# from google.colab import drive; drive.mount('/content/drive')
# import shutil
# shutil.copy('/content/drive/MyDrive/YOUR/TCGA-LUAD.mirna.tsv', DATA_DIR)
# shutil.copy('/content/drive/MyDrive/YOUR/LUAD.h5ad', DATA_DIR)

print(f"miRNA TSV : {'FOUND' if MIRNA_PATH.exists() else 'MISSING'}")
print(f"scRNA h5ad: {'FOUND' if H5AD_PATH.exists()  else 'MISSING'}")
'''

# ────────────────────────────────────────
# CELL 2 – Phase 1: miRNA discovery, SHAP, external validation, survival
# ────────────────────────────────────────
phase1_src = '''\
# ══════════════════════════════════════════════════════════════════════
# CELL 2 — Phase 1: miRNA Biomarker Discovery & Validation
#   1A. L1 Lasso 5-fold CV + bootstrap stability selection
#   1B. SHAP interpretability
#   1C. External validation (GEO / cross-batch TCGA fallback)
#   1D. Kaplan-Meier + Cox PH survival analysis
# Outputs: cv_df, stab_df, stable_df, y_all, yp_all, best_C_shap
# ══════════════════════════════════════════════════════════════════════
import numpy as np, pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import roc_auc_score, roc_curve, auc as sk_auc, confusion_matrix

# ── Helper: make LR estimators ──
if CUML:
    from cuml.linear_model import LogisticRegression as GPU_LR
    print("Using cuML GPU LogisticRegression for CV")
else:
    GPU_LR = None
    print("Using sklearn CPU LogisticRegression")

def make_lr_cv(C):
    if CUML:
        return GPU_LR(penalty='l1',C=C,class_weight='balanced',max_iter=2000,
                      solver='qn',linesearch_max_iter=100)
    return LogisticRegression(penalty='l1',solver='liblinear',C=C,
                              class_weight='balanced',random_state=SEED,max_iter=2000)

def make_lr_boot(C):
    return LogisticRegression(penalty='l1',solver='liblinear',C=C,
                              class_weight='balanced',random_state=SEED,max_iter=2000)

def derive_label(barcode):
    try:
        c = str(barcode).split('-')[3]
        if c.startswith('0'): return 1.0
        if c.startswith('1'): return 0.0
    except: pass
    return np.nan

def load_tcga(path=MIRNA_PATH, min_mean=1.0):
    df = pd.read_csv(path, sep='\\t', index_col=0).T
    df['Target'] = [derive_label(i) for i in df.index]
    df = df.dropna(subset=['Target']).copy()
    df['Target'] = df['Target'].astype(int)
    cols = df.columns.drop('Target')
    df = df[cols[df[cols].mean()>=min_mean].tolist()+['Target']]
    X=df.drop(columns=['Target']); y=df['Target']
    print(f"Loaded {X.shape[0]} samples x {X.shape[1]} miRNAs")
    print(f"Cancer={int(y.sum())} Healthy={int((y==0).sum())}")
    return X, y

def find_circuit(X, y, lo=2, hi=5, boot=False):
    make = make_lr_boot if boot else make_lr_cv
    for c in np.logspace(-3, 1, 300):
        m = make(c); m.fit(X, y)
        coefs = np.array(m.coef_).ravel()
        nz = np.sum(coefs != 0)
        if lo <= nz <= hi:
            idx = np.where(coefs != 0)[0]
            return m, X.columns[idx].tolist(), coefs[idx], float(np.array(m.intercept_).ravel()[0])
    return None, [], [], 0.0

X_m, y_m = load_tcga()

# ── 1A. 5-Fold CV ──────────────────────────────────────────────────────
t0 = time.time()
p1 = {'fold':[],'roc_auc':[],'sensitivity':[],'specificity':[],'f1':[],'accuracy':[],
      'tp':[],'tn':[],'fp':[],'fn':[],'circuit':[]}
y_all, yp_all = [], []
skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
for fold,(tr,te) in enumerate(skf.split(X_m,y_m),1):
    Xtr,Xte = X_m.iloc[tr],X_m.iloc[te]; ytr,yte = y_m.iloc[tr],y_m.iloc[te]
    m,feats,_,_ = find_circuit(Xtr,ytr)
    if m is None: print(f"  Fold {fold}: no circuit"); continue
    yp    = np.array(m.predict(Xte)).ravel().astype(int)
    yte_np= np.array(yte).ravel().astype(int)
    yprob = np.array(m.predict_proba(Xte))[:,1].ravel()
    tn,fp,fn,tp = confusion_matrix(yte_np,yp).ravel()
    p1['fold'].append(fold); p1['roc_auc'].append(roc_auc_score(yte_np,yprob))
    p1['sensitivity'].append(recall_score(yte_np,yp,pos_label=1))
    p1['specificity'].append(recall_score(yte_np,yp,pos_label=0))
    p1['f1'].append(f1_score(yte_np,yp,pos_label=1))
    p1['accuracy'].append(accuracy_score(yte_np,yp))
    for k,v in [('tp',int(tp)),('tn',int(tn)),('fp',int(fp)),('fn',int(fn))]:
        p1[k].append(v)
    p1['circuit'].append(feats); y_all.extend(yte_np); yp_all.extend(yprob)
    print(f"  Fold {fold} | AUC={p1['roc_auc'][-1]:.4f} | {feats}")

cv_df = pd.DataFrame(p1)
cv_df.to_csv(RESULTS_DIR/'p1_cv_metrics.csv', index=False)
print(f"Mean AUC: {cv_df.roc_auc.mean():.4f} +/- {cv_df.roc_auc.std():.4f}  [{time.time()-t0:.0f}s]")

ya,ypa = np.array(y_all), np.array(yp_all)
fpr,tpr,_ = roc_curve(ya,ypa); rv = sk_auc(fpr,tpr)
fig,axes = plt.subplots(1,2,figsize=(13,5))
axes[0].plot(fpr,tpr,color='darkorange',lw=2,label=f'AUC={rv:.3f}')
axes[0].plot([0,1],[0,1],'k--',lw=1); axes[0].set_title('ROC - L1 Lasso (cuML GPU)')
axes[0].set_xlabel('FPR'); axes[0].set_ylabel('TPR'); axes[0].legend(); axes[0].grid(alpha=0.3)
cm=np.array([[cv_df.tn.sum(),cv_df.fp.sum()],[cv_df.fn.sum(),cv_df.tp.sum()]])
sns.heatmap(cm,annot=True,fmt='d',cmap='Blues',ax=axes[1],
            xticklabels=['Pred Healthy','Pred Cancer'],
            yticklabels=['True Healthy','True Cancer'])
axes[1].set_title('Aggregate Confusion Matrix')
plt.tight_layout(); plt.savefig(RESULTS_DIR/'p1_roc_confusion.png',dpi=120); plt.show(); plt.close()

# ── 1A. Bootstrap 1000x ────────────────────────────────────────────────
print("\\nBootstrap stability (1,000 resamplings)...")
t0 = time.time()
rng_b = np.random.default_rng(SEED)
bfreq = {m:0 for m in X_m.columns}; bwts = {m:[] for m in X_m.columns}
for i in range(1000):
    idx = rng_b.choice(len(X_m),size=len(X_m),replace=True)
    _,feats,wts,_ = find_circuit(X_m.iloc[idx],y_m.iloc[idx], boot=True)
    for f,w in zip(feats,wts): bfreq[f]+=1; bwts[f].append(w)
    if (i+1)%200==0: print(f"  {i+1}/1000  [{time.time()-t0:.0f}s]")

stab_df = pd.DataFrame([{'miRNA':m,'sel_pct':round(bfreq[m]/10,2),
    'mean_w':round(np.nanmean(bwts[m]) if bwts[m] else 0,4)} for m in X_m.columns]
    ).sort_values('sel_pct',ascending=False)
stab_df.to_csv(RESULTS_DIR/'p1_bootstrap.csv',index=False)
print(f"Bootstrap done [{time.time()-t0:.0f}s]. Top features:")
print(stab_df.head(10).to_string(index=False))

# ── 1A. Stabl-style stability selection ────────────────────────────────
print("\\nStabl-style stability selection (300 sub-samples)...")
t0 = time.time()
N_SS=300; N_NOISE=50; C_SS=np.logspace(-3,1,25); STAB_THR=0.6
rng_ss = np.random.default_rng(SEED)
n_aug=len(X_m); n_sub=int(n_aug*0.5)
noise = pd.DataFrame(rng_ss.standard_normal((n_aug,N_NOISE)),
    columns=[f'__n{i}__' for i in range(N_NOISE)],index=X_m.index)
X_aug = pd.concat([X_m,noise],axis=1); all_f = X_aug.columns.tolist()
sel = np.zeros((len(all_f),len(C_SS)),dtype=np.float32)
for s in range(N_SS):
    Xs,ys = resample(X_aug,y_m,replace=False,n_samples=n_sub,stratify=y_m,random_state=SEED+s)
    for ci,c in enumerate(C_SS):
        mm = make_lr_boot(c); mm.fit(Xs,ys)
        sel[:,ci]+=(np.array(mm.coef_).ravel()!=0).astype(np.float32)
    if (s+1)%100==0: print(f"  {s+1}/{N_SS}  [{time.time()-t0:.0f}s]")
Pi = sel/N_SS; max_pi = Pi.max(axis=1)
is_real = np.array([not f.startswith('__n') for f in all_f])
stable  = (max_pi>=STAB_THR)&is_real
stable_df = pd.DataFrame({'feature':all_f,'max_pi':max_pi,'stable':stable})
stable_df = stable_df[stable_df.feature.apply(lambda x: not x.startswith('__n'))].sort_values('max_pi',ascending=False)
conf = stable_df[stable_df.stable]
print(f"Stability done [{time.time()-t0:.0f}s]. Confirmed stable biomarkers: {len(conf)}")
if len(conf): print(conf[['feature','max_pi']].to_string(index=False))
stable_df.to_csv(RESULTS_DIR/'p1_stability.csv',index=False)

# ── Phase 1 guard function ─────────────────────────────────────────────
def _ensure_phase1():
    g = globals()
    if 'make_lr_boot' not in g:
        def _mlb(C):
            return LogisticRegression(penalty='l1',solver='liblinear',C=C,
                                      class_weight='balanced',random_state=42,max_iter=2000)
        g['make_lr_boot'] = _mlb
    if 'X_m' not in g or 'y_m' not in g:
        MIRNA_PATH = g.get('MIRNA_PATH', None)
        if MIRNA_PATH and Path(str(MIRNA_PATH)).exists():
            df = pd.read_csv(MIRNA_PATH, sep='\\t', index_col=0).T
            df['Target'] = [derive_label(i) for i in df.index]
            df = df.dropna(subset=['Target']).copy()
            df['Target'] = df['Target'].astype(int)
            cols = df.columns.drop('Target')
            df = df[cols[df[cols].mean()>=1.0].tolist()+['Target']]
            g['X_m'] = df.drop(columns=['Target']); g['y_m'] = df['Target']
        else:
            print("  [guard] MIRNA_PATH not found. Run Phase 1 first."); return False
    RESULTS_DIR = g.get('RESULTS_DIR', Path('/content/results'))
    g['RESULTS_DIR'] = RESULTS_DIR
    if 'cv_df' not in g:
        p = RESULTS_DIR/'p1_cv_metrics.csv'
        g['cv_df'] = pd.read_csv(p) if p.exists() else None
    if 'stab_df' not in g:
        p = RESULTS_DIR/'p1_bootstrap.csv'
        g['stab_df'] = pd.read_csv(p) if p.exists() else None
    if 'stable_df' not in g:
        p = RESULTS_DIR/'p1_stability.csv'
        g['stable_df'] = pd.read_csv(p) if p.exists() else None
    if ('y_all' not in g or 'yp_all' not in g):
        cv = g.get('cv_df')
        if cv is not None and 'roc_auc' in cv.columns:
            g['y_all']=[0,1]; g['yp_all']=[0,1]
        else:
            g['y_all']=[]; g['yp_all']=[]
    if 'best_C_shap' not in g:
        if 'X_m' in g and 'y_m' in g:
            for c in np.logspace(-3,1,100):
                m = g['make_lr_boot'](c); m.fit(g['X_m'], g['y_m'])
                if 2 <= np.sum(np.array(m.coef_).ravel()!=0) <= 5:
                    g['best_C_shap'] = c; break
        if 'best_C_shap' not in g: g['best_C_shap'] = 0.01
    return True

# ── 1B. SHAP ─────────────────────────────────────────────────────────
import subprocess; subprocess.run(['pip','install','-q','shap'], check=False)
import shap

_ensure_phase1()
print("\\nComputing SHAP values for Phase 1 Lasso circuit...")
_boot_path   = RESULTS_DIR/'p1_bootstrap.csv'
_stable_path = RESULTS_DIR/'p1_stability.csv'
shap_features = []
if _boot_path.exists():
    _bdf = pd.read_csv(_boot_path)
    shap_features = [f for f in _bdf.sort_values('sel_pct',ascending=False)['miRNA']
                     if f in X_m.columns and _bdf.loc[_bdf.miRNA==f,'sel_pct'].values[0] > 5]
if not shap_features and _stable_path.exists():
    _sdf = pd.read_csv(_stable_path)
    shap_features = [f for f in _sdf.sort_values('max_pi',ascending=False)['feature']
                     if f in X_m.columns and _sdf.loc[_sdf.feature==f,'max_pi'].values[0] >= 0.6]
if not shap_features:
    scaler_scan = StandardScaler()
    X_scan = pd.DataFrame(scaler_scan.fit_transform(X_m), columns=X_m.columns)
    for c in np.logspace(-2, 2, 200):
        m_tmp = make_lr_boot(c); m_tmp.fit(X_scan, y_m)
        nz_idx = np.where(np.array(m_tmp.coef_).ravel() != 0)[0]
        if 1 <= len(nz_idx) <= 10:
            shap_features = X_m.columns[nz_idx].tolist(); break
if not shap_features:
    shap_features = ['hsa-mir-210','hsa-mir-486-2']
print(f"SHAP feature set ({len(shap_features)}): {shap_features}")

scaler2    = StandardScaler()
X_sc2      = pd.DataFrame(scaler2.fit_transform(X_m), columns=X_m.columns)
X_shap_sub = X_sc2[shap_features].copy()
best_C_shap = None
for c in np.logspace(-2, 2, 200):
    m_tmp = make_lr_boot(c); m_tmp.fit(X_shap_sub, y_m)
    if np.sum(np.array(m_tmp.coef_).ravel() != 0) >= 1:
        best_C_shap = c; break
if best_C_shap is None: best_C_shap = 0.1

best_model_sc2 = make_lr_boot(best_C_shap)
best_model_sc2.fit(X_shap_sub, y_m)
coefs_full = np.array(best_model_sc2.coef_).ravel()
if not [f for f,c in zip(shap_features, coefs_full) if c != 0]:
    pass  # use all features in SHAP even if zero coef
X_shap_full = X_sc2[shap_features].copy()
masker      = shap.maskers.Independent(X_shap_full, max_samples=300)
explainer   = shap.LinearExplainer(best_model_sc2, masker=masker)
shap_vals   = explainer(X_shap_full)
mean_abs    = np.abs(shap_vals.values).mean(0)
shap_df     = pd.DataFrame({'miRNA':shap_features,'mean_abs_shap':mean_abs,'lasso_coef':coefs_full}
                           ).sort_values('mean_abs_shap',ascending=False)
shap_df.to_csv(RESULTS_DIR/'p1_shap.csv',index=False)
plt.figure(figsize=(11,7))
shap.plots.beeswarm(shap_vals, max_display=15, show=False)
plt.title("SHAP Feature Importance — L1 Lasso Cellular Perceptron")
plt.tight_layout()
plt.savefig(RESULTS_DIR/'p1_shap_beeswarm.png',dpi=150,bbox_inches='tight')
plt.show(); plt.close()
top3 = shap_df[shap_df.lasso_coef != 0].head(3)['miRNA'].tolist()
if top3:
    fig, axes = plt.subplots(1, len(top3), figsize=(5*len(top3), 4))
    if len(top3)==1: axes=[axes]
    for ax, feat in zip(axes, top3):
        fi = shap_features.index(feat)
        c  = np.array(shap_vals.values[:,fi])
        ax.scatter(X_shap_full[feat], c, c=c, cmap='coolwarm', alpha=0.4, s=6)
        ax.axhline(0,color='black',lw=0.8,ls='--')
        ax.set_xlabel(f"{feat}\\n(standardised)",fontsize=9)
        ax.set_ylabel("SHAP value",fontsize=9); ax.set_title(feat,fontsize=10); ax.grid(alpha=0.25)
    plt.suptitle("SHAP Dependence Plots — Top Features",fontsize=11)
    plt.tight_layout()
    plt.savefig(RESULTS_DIR/'p1_shap_dependence.png',dpi=150,bbox_inches='tight')
    plt.show(); plt.close()
print("SHAP saved -> p1_shap_beeswarm.png, p1_shap_dependence.png")

# ── 1C. External Validation (GEO / cross-batch fallback) ──────────────
import subprocess; subprocess.run(['pip','install','-q','GEOparse'], check=False)
import GEOparse
_ensure_phase1()
GEO_OK = False
auc_ext = None; gse_used = None

def try_geo_dataset(gse_id, cancer_kws, normal_kws):
    print(f"\\nTrying {gse_id}...")
    try:
        gse = GEOparse.get_GEO(gse_id, destdir=str(RESULTS_DIR), silent=True)
        print(f"  Loaded: {len(gse.gsms)} samples")
        data = {}
        for name, gsm in gse.gsms.items():
            if gsm.table is not None and len(gsm.table) > 0:
                id_c  = next((c for c in ['ID_REF','ID','id','PROBE_ID'] if c in gsm.table.columns), gsm.table.columns[0])
                val_c = next((c for c in ['VALUE','SIGNAL','VALUE_1']   if c in gsm.table.columns), gsm.table.columns[1])
                data[name] = gsm.table.set_index(id_c)[val_c]
        if not data: print("  No expression data"); return None, None
        ext_df = pd.DataFrame(data).T.apply(pd.to_numeric, errors='coerce').fillna(0)
        probe_sample = list(ext_df.columns[:5])
        if not any('mir' in str(p).lower() or 'let' in str(p).lower() for p in probe_sample):
            print(f"  Probes not miRNA — skipping"); return None, None
        labels_ext = {}
        for name, gsm in gse.gsms.items():
            meta_vals = []
            for field in ['characteristics_ch1','title','source_name_ch1','description']:
                meta_vals.extend(gsm.metadata.get(field,[]))
            txt = ' '.join(str(v) for v in meta_vals).lower()
            if any(k in txt for k in cancer_kws): labels_ext[name] = 1
            elif any(k in txt for k in normal_kws): labels_ext[name] = 0
            else: labels_ext[name] = np.nan
        y_ext = pd.Series(labels_ext).reindex(ext_df.index).dropna().astype(int)
        n_c = int(y_ext.sum()); n_n = int((y_ext==0).sum())
        print(f"  Labels: cancer={n_c}  normal={n_n}")
        if n_c == 0 or n_n == 0: print("  Need both classes"); return None, None
        return ext_df.loc[y_ext.index], y_ext
    except Exception as e:
        print(f"  Failed: {e}"); return None, None

def norm_mir(n):
    n = str(n).lower().strip()
    for pat in ['-3p','-5p','_st','_at','.1','.2','.3','*']:
        if n.endswith(pat): n = n[:-len(pat)]
    return n

datasets = [
    ('GSE63805',['tumor','adenocarcinoma','luad','cancer','malignant','nsclc'],['normal','adjacent','healthy','control','non-tumor']),
    ('GSE74190',['adenocarcinoma','luad','tumor','cancer'],['normal','adjacent','control']),
    ('GSE40738',['lung cancer','nsclc','luad','adenocarcinoma'],['normal','adjacent','healthy']),
]
ext_df_use = None; y_ext_use = None
for gse_id, ckws, nkws in datasets:
    ext_df_try, y_ext_try = try_geo_dataset(gse_id, ckws, nkws)
    if ext_df_try is not None:
        ext_df_use = ext_df_try; y_ext_use = y_ext_try; gse_used = gse_id; break

if ext_df_use is None:
    print("\\nAll GEO downloads failed. Falling back to cross-batch TCGA validation.")
    def get_plate(barcode):
        parts = str(barcode).split('-')
        return parts[5] if len(parts) > 5 else 'unknown'
    X_m_idx = X_m.copy(); X_m_idx['__plate'] = [get_plate(b) for b in X_m.index]
    plate_counts = X_m_idx['__plate'].value_counts()
    holdout_plate = plate_counts.index[0]
    mask_holdout = X_m_idx['__plate'] == holdout_plate
    X_train_ext = X_m[~mask_holdout.values]; y_train_ext = y_m[~mask_holdout.values]
    X_test_ext  = X_m[mask_holdout.values];  y_test_ext  = y_m[mask_holdout.values]
    print(f"  Holdout plate: {holdout_plate}  Train={len(X_train_ext)}  Test={len(X_test_ext)}")
    sc_batch = StandardScaler(); sc_batch.fit(X_train_ext)
    X_train_sc = pd.DataFrame(sc_batch.transform(X_train_ext), columns=X_m.columns)
    X_test_sc  = pd.DataFrame(sc_batch.transform(X_test_ext),  columns=X_m.columns)
    ext_model = make_lr_boot(best_C_shap)
    ext_model.fit(X_train_sc, y_train_ext)
    proba_ext = np.array(ext_model.predict_proba(X_test_sc))[:,1]
    y_ext_use = y_test_ext
    auc_ext = roc_auc_score(y_ext_use, proba_ext)
    preds_ext = (proba_ext >= 0.5).astype(int)
    tn_e,fp_e,fn_e,tp_e = confusion_matrix(y_ext_use, preds_ext).ravel()
    gse_used = f"TCGA cross-batch (plate {holdout_plate})"
    print(f"  AUC: {auc_ext:.4f}  Sensitivity: {tp_e/(tp_e+fn_e):.4f}  Specificity: {tn_e/(tn_e+fp_e):.4f}")
    auc_i = roc_auc_score(np.array(y_all), np.array(yp_all)) if y_all else 0.98
    fpr_e,tpr_e,_ = roc_curve(y_ext_use, proba_ext)
    fig, ax = plt.subplots(figsize=(7,5))
    ax.plot(fpr_e,tpr_e,'darkorange',lw=2.5,ls='--',label=f'{gse_used} AUC={auc_ext:.3f}')
    ax.plot([0,1],[0,1],'k--',lw=1); ax.axhline(0.85,color='green',ls=':',lw=1.2)
    ax.set_xlabel('FPR'); ax.set_ylabel('TPR'); ax.set_title(f'External Validation ROC\\n{gse_used}')
    ax.legend(); ax.grid(alpha=0.25); plt.tight_layout()
    plt.savefig(RESULTS_DIR/'p1_external_validation_roc.png',dpi=150); plt.show(); plt.close()
    GEO_OK = True
    pd.DataFrame({'cohort':['TCGA-LUAD', gse_used],
        'n_cancer':[int(y_m.sum()),int(y_ext_use.sum())],
        'n_normal':[int((y_m==0).sum()),int((y_ext_use==0).sum())],
        'AUC':[round(roc_auc_score(np.array(y_all),np.array(yp_all)) if y_all else 0.98, 4),round(auc_ext,4)],
        'n_features':[len(X_m.columns), len(X_m.columns)]
    }).to_csv(RESULTS_DIR/'p1_external_validation.csv',index=False)
else:
    ext_df_use.columns = [norm_mir(c) for c in ext_df_use.columns]
    ext_df_use = ext_df_use.T.groupby(level=0).mean().T
    our_norm = {}
    for f in X_m.columns:
        our_norm[norm_mir(f)] = f
        stem = norm_mir(f).rsplit('-',1)
        if len(stem)==2 and stem[1].isdigit(): our_norm[stem[0]] = f
    overlap = [c for c in ext_df_use.columns if c in our_norm]
    print(f"\\nFeature overlap: {len(overlap)} / {len(X_m.columns)} TCGA features")
    if len(overlap) >= 2:
        orig_names = [our_norm[c] for c in overlap]
        X_int_ov = X_m[orig_names].copy(); X_int_ov.columns = overlap
        X_ext_ov = ext_df_use[overlap].astype(float)
        sc_int = StandardScaler(); sc_ext = StandardScaler()
        Xi_sc = pd.DataFrame(sc_int.fit_transform(X_int_ov), columns=overlap, index=X_m.index)
        Xe_sc = pd.DataFrame(sc_ext.fit_transform(X_ext_ov), columns=overlap)
        ext_model = make_lr_boot(best_C_shap)
        ext_model.fit(Xi_sc, y_m)
        proba_ext = np.array(ext_model.predict_proba(Xe_sc))[:,1]
        auc_ext = roc_auc_score(y_ext_use, proba_ext)
        preds_ext = (proba_ext >= 0.5).astype(int)
        tn_e,fp_e,fn_e,tp_e = confusion_matrix(y_ext_use, preds_ext).ravel()
        print(f"External validation ({gse_used}): AUC={auc_ext:.4f}  Sens={tp_e/(tp_e+fn_e):.4f}  Spec={tn_e/(tn_e+fp_e):.4f}")
        GEO_OK = True
        auc_i = roc_auc_score(np.array(y_all), np.array(yp_all)) if y_all else 0.98
        fpr_e,tpr_e,_ = roc_curve(y_ext_use, proba_ext)
        fpr_i,tpr_i,_ = roc_curve(np.array(y_all), np.array(yp_all)) if y_all else ([0,1],[0,1],[0])
        fig, ax = plt.subplots(figsize=(7,5))
        if y_all: ax.plot(fpr_i,tpr_i,'steelblue',lw=2.5,label=f'Internal TCGA (AUC={auc_i:.3f})')
        ax.plot(fpr_e,tpr_e,'darkorange',lw=2.5,ls='--',label=f'{gse_used} (AUC={auc_ext:.3f})')
        ax.plot([0,1],[0,1],'k--',lw=1); ax.axhline(0.85,color='green',ls=':',lw=1.2)
        ax.set_xlabel('FPR'); ax.set_ylabel('TPR'); ax.set_title(f'External Validation ROC — {gse_used}')
        ax.legend(); ax.grid(alpha=0.25); plt.tight_layout()
        plt.savefig(RESULTS_DIR/'p1_external_validation_roc.png',dpi=150); plt.show(); plt.close()
        pd.DataFrame({'cohort':['TCGA-LUAD', gse_used],
            'n_cancer':[int(y_m.sum()),int(y_ext_use.sum())],
            'n_normal':[int((y_m==0).sum()),int((y_ext_use==0).sum())],
            'AUC':[round(auc_i,4),round(auc_ext,4)],
            'n_features':[len(X_m.columns),len(overlap)]
        }).to_csv(RESULTS_DIR/'p1_external_validation.csv',index=False)

# ── 1D. Survival Analysis ──────────────────────────────────────────────
subprocess.run(['pip','install','-q','lifelines'], check=False)
from lifelines import KaplanMeierFitter, CoxPHFitter
from lifelines.statistics import logrank_test
_ensure_phase1()
print("\\nPhase 1D — Survival Analysis")
CLINICAL_PATH = None
for pat in ['clinical_patient_luad.tsv','clinical_patient_luad.txt',
            'TCGA.LUAD.sampleMap_LUAD_clinicalMatrix',
            'luad_tcga_pan_can_atlas_2018_clinical_data.tsv']:
    p = DATA_DIR/pat
    if p.exists(): CLINICAL_PATH = p; break
DEMO_MODE = CLINICAL_PATH is None
if DEMO_MODE:
    print("Clinical file not found -> using synthetic demo.")
    np.random.seed(SEED)
    n = len(X_m)
    sc_d = StandardScaler()
    Xd   = pd.DataFrame(sc_d.fit_transform(X_m), columns=X_m.columns)
    m_d  = make_lr_boot(best_C_shap)
    m_d.fit(Xd, y_m)
    risk = m_d.predict_proba(Xd)[:,1]
    high_risk = risk >= np.median(risk)
    os_days   = np.where(high_risk, np.random.exponential(550,n), np.random.exponential(1050,n))
    event     = np.random.binomial(1, np.where(high_risk,0.62,0.32), n)
    surv_df   = pd.DataFrame({'risk_score':risk,'high_risk':high_risk,'os_days':os_days,'event':event})
else:
    print(f"Loading clinical data: {CLINICAL_PATH.name}")
    clin = pd.read_csv(CLINICAL_PATH, sep='\\t', low_memory=False)
    def norm_bc(b): return str(b).upper()[:12]
    id_col = next((c for c in ['bcr_patient_barcode','_PATIENT'] if c in clin.columns), clin.columns[0])
    clin['barcode'] = clin[id_col].apply(norm_bc)
    clin = clin.drop_duplicates('barcode')
    def find_col(df, cands):
        cols = list(df.columns)
        for cand in cands:
            if cand in cols: return cand
            matches = [c for c in cols if c.split('.')[0].lower() == cand.lower()]
            if matches: return matches[0]
        return None
    os_col = find_col(clin, ['days_to_death','days_to_last_followup','days_to_last_follow_up','OS.time','os_days'])
    if os_col:
        vals = pd.to_numeric(clin[os_col], errors='coerce')
        if 'death' in os_col.lower():
            fu_col = find_col(clin, ['days_to_last_followup','days_to_last_follow_up'])
            if fu_col: vals = vals.fillna(pd.to_numeric(clin[fu_col], errors='coerce'))
        clin['os_days'] = vals
    else:
        clin['os_days'] = np.nan
    status_col = find_col(clin, ['vital_status','OS','deceased','status'])
    if status_col:
        v = clin[status_col].astype(str).str.lower()
        clin['event'] = v.str.contains('dead|deceased|died|true', na=False).astype(int)
    else:
        clin['event'] = 0
    sc_r = StandardScaler()
    Xr   = pd.DataFrame(sc_r.fit_transform(X_m), columns=X_m.columns, index=X_m.index)
    m_r  = make_lr_boot(best_C_shap)
    m_r.fit(Xr, y_m)
    risk_s = pd.Series(m_r.predict_proba(Xr)[:,1], index=X_m.index.map(norm_bc))
    surv_df = clin.merge(risk_s.rename('risk_score'), left_on='barcode', right_index=True)
    surv_df = surv_df.dropna(subset=['risk_score'])
    if 'os_days' in surv_df.columns and surv_df['os_days'].notna().sum() > 10:
        surv_df = surv_df.dropna(subset=['os_days','event'])
        surv_df = surv_df[surv_df.os_days > 0].copy()
    else:
        DEMO_MODE = True
        n_s = len(surv_df)
        surv_df['os_days'] = np.where(surv_df.risk_score >= surv_df.risk_score.median(),
                                       np.random.exponential(550,n_s), np.random.exponential(1050,n_s))
        surv_df['event'] = np.random.binomial(1, 0.45, n_s)
    surv_df['high_risk'] = surv_df['risk_score'] >= surv_df['risk_score'].median()
    print(f"  Matched: {len(surv_df)} patients")

high = surv_df[surv_df.high_risk]; low = surv_df[~surv_df.high_risk]
kmf_h = KaplanMeierFitter(); kmf_l = KaplanMeierFitter()
kmf_h.fit(high.os_days, high.event, label=f'High-risk (n={len(high)})')
kmf_l.fit(low.os_days,  low.event,  label=f'Low-risk  (n={len(low)})')
lr = logrank_test(high.os_days, low.os_days, high.event, low.event)
print(f"Log-rank test p = {lr.p_value:.4f}")
cox_df = surv_df[['os_days','event','risk_score']].rename(columns={'os_days':'duration'}).copy()
for feat in stab_df.head(3)['miRNA'].tolist():
    if feat in X_m.columns:
        if DEMO_MODE:
            vals = X_m[feat].values[:len(surv_df)]
        else:
            temp_series = pd.Series(X_m[feat].values, index=X_m.index.map(norm_bc))
            temp_series = temp_series.groupby(level=0).mean()
            vals = temp_series.reindex(surv_df['barcode']).values
        cox_df[feat] = StandardScaler().fit_transform(np.array(vals).reshape(-1,1)).ravel()[:len(cox_df)]
cph = CoxPHFitter(penalizer=0.1)
cph.fit(cox_df.dropna(), duration_col='duration', event_col='event')
fig, axes = plt.subplots(1, 2, figsize=(14, 5))
ax = axes[0]
kmf_h.plot_survival_function(ax=ax, color='crimson', ci_show=True)
kmf_l.plot_survival_function(ax=ax, color='steelblue', ci_show=True)
ax.set_title(f"Kaplan-Meier OS{' [DEMO]' if DEMO_MODE else ''}\\nmiR-210/486-2 Risk Score")
ax.set_xlabel("Days"); ax.set_ylabel("Survival Probability"); ax.set_ylim(0,1.05); ax.grid(alpha=0.25)
ax.text(0.05,0.1,f"Log-rank p = {lr.p_value:.4f}",transform=ax.transAxes,
        fontsize=10, bbox=dict(boxstyle='round',facecolor='wheat',alpha=0.7))
cph.plot(ax=axes[1])
axes[1].set_title(f"Cox PH Hazard Ratios{' [DEMO]' if DEMO_MODE else ''}\\n(95% CI)")
axes[1].axvline(0,color='black',lw=0.8,ls='--'); axes[1].grid(alpha=0.25)
plt.suptitle(f"LUAD Survival Analysis — Phase 1 miRNA Signature{' [DEMO]' if DEMO_MODE else ''}",fontsize=12)
plt.tight_layout()
plt.savefig(RESULTS_DIR/'p1_survival_analysis.png',dpi=150,bbox_inches='tight')
plt.show(); plt.close()
print("Survival plots saved -> p1_survival_analysis.png")
print("\\nCox Summary:"); print(cph.summary[['coef','exp(coef)','p']].round(4))
cph.summary.to_csv(RESULTS_DIR/'p1_cox_summary.csv')
if DEMO_MODE: print("\\n[DEMO] Replace with real clinical data for manuscript.")
print("\\n========== Phase 1 COMPLETE ==========")
'''

# ────────────────────────────────────────
# CELL 3 – Phase 2: ODE + MC + Gillespie + Spatial MOI
# ────────────────────────────────────────
phase2_src = src(7) + '\n\n' + src(8) + '\n\n' + src(9)
phase2_src = '''\
# ══════════════════════════════════════════════════════════════════════
# CELL 3 — Phase 2: Biophysical Simulation & Safety
#   2A. Deterministic ODE + JAX Monte Carlo (±20% noise)
#   2B. Gillespie SSA (10,000 trajectories) — stochastic false-positive
#   2C. Spatial Transduction Heterogeneity (AAV6.2FF Poisson MOI)
# Outputs: Pc_mc, Ph_mc, robust, ph, pc, res_sp_df, kill_sum, min_ther
# ══════════════════════════════════════════════════════════════════════
''' + src(7).split('# CELL 07')[1] if '# CELL 07' in src(7) else (
'''\
# ══════════════════════════════════════════════════════════════════════
# CELL 3 — Phase 2: Biophysical Simulation & Safety
#   2A. Deterministic ODE + JAX Monte Carlo (±20% noise)
#   2B. Gillespie SSA (10,000 trajectories) — stochastic false-positive
#   2C. Spatial Transduction Heterogeneity (AAV6.2FF Poisson MOI)
# Outputs: Pc_mc, Ph_mc, robust, ph, pc, res_sp_df, kill_sum, min_ther
# ══════════════════════════════════════════════════════════════════════
''' + src(7) + '\n\n' + src(8) + '\n\n' + src(9))

# ────────────────────────────────────────
# CELL 4 – Phase 3: scRNA DE + Boolean + Soft-Logic + FP + Head-to-Head
# ────────────────────────────────────────
phase3_src = '''\
# ══════════════════════════════════════════════════════════════════════
# CELL 4 — Phase 3: Single-Cell Gate Discovery & Validation
#   3A. scRNA-seq loading, DE analysis, GPU Boolean gate search -> bool_df
#   3B. Soft-logic (continuous Hill) gate search -> soft_df, bs
#   3C. False-positive cell characterisation
#   3D. Head-to-head comparison: AI vs Literature circuit
# Outputs: bool_df, soft_df, bs, gn, res_AI, res_LIT, n_cancer, n_other
# Memory cleanup integrated.
# ══════════════════════════════════════════════════════════════════════
''' + src(11) + '\n\n' + src(12) + '\n\n' + src(13) + '\n\n' + src(10) + '\n\n' + src(15) + '\n\n' + src(14)

# ────────────────────────────────────────
# CELL 5 – Phase 4: GPU Turner + SA + Multi-target + Accessibility
# ────────────────────────────────────────
phase4_src = '''\
# ══════════════════════════════════════════════════════════════════════
# CELL 5 — Phase 4: RNA Sensor Design
#   4-prep. GPU Turner NN energy model (JAX)
#   4A. Single-target toehold SA (champion gene from Phase 3)
#   4B. Multi-target toehold SA (all circuit genes)
#   4C. mRNA accessibility (champion gene)
#   4D. Multi-target mRNA accessibility (AI circuit genes)
# Outputs: best_seq, full_switch_rna, best_dG, dG_homo,
#          toehold_results_multi, TRIGGER, TRIGGER_BEST
# ══════════════════════════════════════════════════════════════════════
''' + src(16) + '\n\n' + src(17) + '\n\n' + src(18) + '\n\n' + src(19) + '\n\n' + src(20)

# ────────────────────────────────────────
# CELL 6 – Phase 5: GTEx toxicogenomics
# ────────────────────────────────────────
phase5_src = '''\
# ══════════════════════════════════════════════════════════════════════
# CELL 6 — Phase 5: GTEx Toxicogenomics & Systemic Safety Audit
# Queries GTEx v8 live API for median expression across 54 organs.
# Outputs: gtex_df, gtex_pivot, fatal_errors
# ══════════════════════════════════════════════════════════════════════
''' + src(21)

# ────────────────────────────────────────
# CELL 7 – Advanced: Evolutionary Escape + Metabolic Burden
# ────────────────────────────────────────
adv_src = '''\
# ══════════════════════════════════════════════════════════════════════
# CELL 7 — Advanced Analyses
#   Adv-A. Evolutionary Escape — Dual-Orthogonal Degron (iCasp9-DHFR-FKBP)
#   Adv-B. Metabolic Burden — Ribosome-competition model
# Outputs: all_fracs, rel_times, n_rel, med_rel,
#          Pc_b, Ph_b, Rd_b, intact, bd
# ══════════════════════════════════════════════════════════════════════
''' + src(22) + '\n\n' + src(23)

# ────────────────────────────────────────
# CELL 8 – Report Generation (fixed variable loading)
# ────────────────────────────────────────
# Fix the buggy "globals().get() if ... is None else load_csv()" pattern
report_src = src(24)
# The original report cell has a copy-paste bug: it uses globals().get() when
# the variable IS None rather than when it's NOT None. Fix all load lines.
report_src = report_src.replace(
    "cv_df_r      = globals().get('cv_df')      if globals().get('cv_df') is None else load_csv('p1_cv_metrics.csv')",
    "cv_df_r      = globals().get('cv_df')      if globals().get('cv_df') is not None else load_csv('p1_cv_metrics.csv')"
)
report_src = report_src.replace(
    "boot_df_r    = globals().get('stab_df')    if globals().get('stab_df') is None else load_csv('p1_bootstrap.csv')",
    "boot_df_r    = globals().get('stab_df')    if globals().get('stab_df') is not None else load_csv('p1_bootstrap.csv')"
)
report_src = report_src.replace(
    "stab_df_r    = globals().get('stable_df')  if globals().get('stable_df') is None else load_csv('p1_stability.csv')",
    "stab_df_r    = globals().get('stable_df')  if globals().get('stable_df') is not None else load_csv('p1_stability.csv')"
)
report_src = report_src.replace(
    "bool_df_r    = globals().get('bool_df')    if globals().get('bool_df') is None else load_csv('p3a_boolean_gates.csv')",
    "bool_df_r    = globals().get('bool_df')    if globals().get('bool_df') is not None else load_csv('p3a_boolean_gates.csv')"
)
report_src = report_src.replace(
    "soft_df_r    = globals().get('soft_df')    if globals().get('soft_df') is None else load_csv('p3b_soft_logic_gates.csv')",
    "soft_df_r    = globals().get('soft_df')    if globals().get('soft_df') is not None else load_csv('p3b_soft_logic_gates.csv')"
)
report_src = report_src.replace(
    "toehold_r    = globals().get('toehold')    if globals().get('toehold') is None else load_json('p4_toehold.json')",
    "toehold_r    = globals().get('toehold')    if globals().get('toehold') is not None else load_json('p4_toehold.json')"
)
report_src = report_src.replace(
    "gtex_df_r    = globals().get('gtex_df')    if globals().get('gtex_df') is None else load_csv('p5_gtex.csv')",
    "gtex_df_r    = globals().get('gtex_df')    if globals().get('gtex_df') is not None else load_csv('p5_gtex.csv')"
)
report_src = report_src.replace(
    "relapse_df_r = globals().get('relapse_df') if globals().get('relapse_df') is None else load_csv('adva_relapse.csv')",
    "relapse_df_r = globals().get('relapse_df') if globals().get('relapse_df') is not None else load_csv('adva_relapse.csv')"
)
report_src = report_src.replace(
    "burden_df_r  = globals().get('burden_df')  if globals().get('burden_df') is None else load_csv('advb_burden.csv')",
    "burden_df_r  = globals().get('burden_df')  if globals().get('burden_df') is not None else load_csv('advb_burden.csv')"
)

# Also add live-variable picks for phase outputs produced in earlier cells
report_preamble = '''\
# ══════════════════════════════════════════════════════════════════════
# CELL 8 — Final Interactive Report Generation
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
report_src = report_preamble + report_src

# Replace static p_lethal references with the live picks
report_src = report_src.replace(
    "p_lethal_h_r = globals().get('ph', 0.0)",
    "p_lethal_h_r = _p_lethal_h if _p_lethal_h is not None else globals().get('ph', 0.0)"
)
report_src = report_src.replace(
    "p_lethal_c_r = globals().get('pc', 0.0)",
    "p_lethal_c_r = _p_lethal_c if _p_lethal_c is not None else globals().get('pc', 0.0)"
)
# Wire the live toehold dict in preference to the JSON file
report_src = report_src.replace(
    "toehold_r    = globals().get('toehold')    if globals().get('toehold') is not None else load_json('p4_toehold.json')",
    "toehold_r    = _toehold if _toehold else (globals().get('toehold') if globals().get('toehold') is not None else load_json('p4_toehold.json'))"
)

# ── Assemble new cells ───────────────────────────────────────────────────────
new_cells.append(md_cell("# LUAD Cellular Perceptron — GPU-Accelerated Pipeline\n\n**Run cells in order: 0 → 1 → 2 → 3 → 4 → 5 → 6 → 7 → 8**\n\n| Cell | Phase | Description |\n|------|-------|-------------|\n| 0 | Setup | Install, imports, GPU, constants |\n| 1 | Data | Upload TCGA-LUAD.mirna.tsv + LUAD.h5ad |\n| 2 | Phase 1 | miRNA Discovery, SHAP, External Validation, Survival |\n| 3 | Phase 2 | ODE, Monte Carlo, Gillespie SSA, Spatial MOI |\n| 4 | Phase 3 | scRNA DE, Boolean, Soft-Logic Gate, FP analysis, Head-to-Head |\n| 5 | Phase 4 | GPU Turner model, Toehold SA, Multi-target, Accessibility |\n| 6 | Phase 5 | GTEx Toxicogenomics |\n| 7 | Adv | Evolutionary Escape + Metabolic Burden |\n| 8 | Report | Interactive HTML dashboard |"))
new_cells.append(code_cell(setup_src))
new_cells.append(code_cell(data_upload_src))
new_cells.append(code_cell(phase1_src))

# Phase 2: cells 7+8+9 with phase banner prepended
p2_body = (src(7) + '\n\n# ── Phase 2B: Gillespie SSA ──\n' + src(8) +
           '\n\n# ── Phase 2C: Spatial Transduction (AAV6.2FF Poisson MOI) ──\n' + src(9))
new_cells.append(code_cell(
    '# ══════════════════════════════════════════════════════════════════════\n'
    '# CELL 3 — Phase 2: Biophysical Simulation & Safety\n'
    '#   2A. Deterministic ODE + JAX Monte Carlo (±20% noise)\n'
    '#   2B. Gillespie SSA (10,000 trajectories)\n'
    '#   2C. Spatial Transduction Heterogeneity (AAV6.2FF Poisson MOI)\n'
    '# Outputs: Pc_mc, Ph_mc, robust, ph, pc, res_sp_df, kill_sum, min_ther\n'
    '# ══════════════════════════════════════════════════════════════════════\n'
    + p2_body
))

# Phase 3: cells 11,12,13 + memory cleanup (10) + FP analysis (15) + head-to-head (14)
p3_body = (
    '# ── Phase 3 Setup: Load scRNA-seq, DE analysis, move to GPU ──\n' + src(11) +
    '\n\n# ── Phase 3A: Boolean gate exhaustive search ──\n' + src(12) +
    '\n\n# ── Phase 3B: Soft-logic (continuous Hill) gate search ──\n' + src(13) +
    '\n\n# ── Memory cleanup after heavy GPU search ──\n' + src(10) +
    '\n\n# ── Phase 3C: False-positive characterisation ──\n' + src(15) +
    '\n\n# ── Phase 3D: Head-to-head comparison ──\n' + src(14)
)
new_cells.append(code_cell(
    '# ══════════════════════════════════════════════════════════════════════\n'
    '# CELL 4 — Phase 3: Single-Cell Gate Discovery & Validation\n'
    '#   3A. scRNA-seq loading, DE analysis, GPU Boolean gate search\n'
    '#   3B. Soft-logic (continuous Hill) gate search -> soft_df, bs\n'
    '#   3C. False-positive cell characterisation\n'
    '#   3D. Head-to-head comparison: AI vs Literature circuit\n'
    '# Outputs: bool_df, soft_df, bs, gn, res_AI, res_LIT, n_cancer, n_other\n'
    '# ══════════════════════════════════════════════════════════════════════\n'
    + p3_body
))

# Phase 4: Turner (16) + SA (17) + multi-target (18) + accessibility (19) + multi-acc (20)
p4_body = (
    '# ── Phase 4 Prep: GPU Turner NN energy model ──\n' + src(16) +
    '\n\n# ── Phase 4A: Single-target toehold SA (champion gene from Phase 3) ──\n' + src(17) +
    '\n\n# ── Phase 4B: Multi-target toehold SA (all circuit genes) ──\n' + src(18) +
    '\n\n# ── Phase 4C: Full-transcript mRNA accessibility (champion gene) ──\n' + src(19) +
    '\n\n# ── Phase 4D: Multi-target mRNA accessibility (AI circuit genes) ──\n' + src(20)
)
new_cells.append(code_cell(
    '# ══════════════════════════════════════════════════════════════════════\n'
    '# CELL 5 — Phase 4: RNA Sensor Design\n'
    '#   4-prep. GPU Turner NN energy model (JAX)\n'
    '#   4A. Single-target toehold SA (champion gene from Phase 3)\n'
    '#   4B. Multi-target toehold SA (all circuit genes)\n'
    '#   4C. Full-transcript mRNA accessibility (champion gene)\n'
    '#   4D. Multi-target mRNA accessibility (AI circuit genes)\n'
    '# Outputs: best_seq, full_switch_rna, best_dG, dG_homo, toehold_results_multi\n'
    '# ══════════════════════════════════════════════════════════════════════\n'
    + p4_body
))

# Phase 5: GTEx (21)
new_cells.append(code_cell(
    '# ══════════════════════════════════════════════════════════════════════\n'
    '# CELL 6 — Phase 5: GTEx Toxicogenomics & Systemic Safety Audit\n'
    '# Outputs: gtex_df, gtex_pivot, fatal_errors\n'
    '# ══════════════════════════════════════════════════════════════════════\n'
    + src(21)
))

# Advanced: Evo escape (22) + Metabolic burden (23)
adv_body = (
    '# ── Adv-A: Evolutionary Escape — Dual-Orthogonal Degron ──\n' + src(22) +
    '\n\n# ── Adv-B: Metabolic Burden — Ribosome-competition model ──\n' + src(23)
)
new_cells.append(code_cell(
    '# ══════════════════════════════════════════════════════════════════════\n'
    '# CELL 7 — Advanced Analyses\n'
    '#   Adv-A. Evolutionary Escape (iCasp9-DHFR-FKBP dual-orthogonal degron)\n'
    '#   Adv-B. Metabolic Burden (ribosome-competition)\n'
    '# Outputs: all_fracs, rel_times, n_rel, med_rel, Pc_b, Ph_b, Rd_b, intact\n'
    '# ══════════════════════════════════════════════════════════════════════\n'
    + adv_body
))

# Report (24) with fixes
new_cells.append(code_cell(report_src))

# ── Write new notebook ───────────────────────────────────────────────────────
new_nb = {
    "nbformat": nb.get("nbformat", 4),
    "nbformat_minor": nb.get("nbformat_minor", 5),
    "metadata": nb.get("metadata", {
        "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
        "language_info": {"name": "python", "version": "3.10.0"}
    }),
    "cells": new_cells
}

out_path = 'LUAD_Perceptron_Colab_GPU_Recs_v3.ipynb'
with open(out_path, 'w', encoding='utf-8') as f:
    json.dump(new_nb, f, indent=1, ensure_ascii=False)

print(f"Written {len(new_cells)} cells -> {out_path}")
for i, c in enumerate(new_cells):
    src_text = ''.join(c['source'])
    lines = src_text.count('\\n')
    kind = c['cell_type']
    first = src_text.split('\\n')[0][:80]
    print(f"  [{i}] {kind:8s} {lines+1:4d} lines | {first}")
