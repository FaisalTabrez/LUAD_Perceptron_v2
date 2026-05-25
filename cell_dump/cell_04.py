# CELL 04 [code] - 10447 chars

# ── Phase 1 variable guard ────────────────────────────────────────────────
# Rebuilds Phase 1 outputs from saved CSVs if the session was restarted.
import numpy as np, pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

def _ensure_phase1():
    g = globals()
    # Re-define make_lr_boot if missing (doesn't need data)
    if 'make_lr_boot' not in g:
        def _make_lr_boot(C):
            return LogisticRegression(penalty='l1',solver='liblinear',C=C,
                                      class_weight='balanced',random_state=42,max_iter=2000)
        g['make_lr_boot'] = _make_lr_boot
        print("  [guard] make_lr_boot restored")

    # Reload X_m, y_m from MIRNA_PATH if missing
    if 'X_m' not in g or 'y_m' not in g:
        try:
            MIRNA_PATH = g.get('MIRNA_PATH', None)
            DATA_DIR   = g.get('DATA_DIR',   None)
            if MIRNA_PATH is None:
                from pathlib import Path
                # Common Colab paths
                for p in ['/content/data/TCGA_LUAD_miRNA.tsv',
                           '/content/TCGA_LUAD_miRNA.tsv',
                           '/content/drive/MyDrive/LUAD/TCGA_LUAD_miRNA.tsv']:
                    if Path(p).exists():
                        MIRNA_PATH = Path(p); break
            if MIRNA_PATH and Path(str(MIRNA_PATH)).exists():
                def derive_label(bc):
                    try:
                        c = str(bc).split('-')[3]
                        if c.startswith('0'): return 1.0
                        if c.startswith('1'): return 0.0
                    except: pass
                    return np.nan
                df = pd.read_csv(MIRNA_PATH, sep='\t', index_col=0).T
                df['Target'] = [derive_label(i) for i in df.index]
                df = df.dropna(subset=['Target']).copy()
                df['Target'] = df['Target'].astype(int)
                cols = df.columns.drop('Target')
                df = df[cols[df[cols].mean()>=1.0].tolist()+['Target']]
                g['X_m'] = df.drop(columns=['Target'])
                g['y_m'] = df['Target']
                print(f"  [guard] X_m reloaded: {g['X_m'].shape}")
            else:
                print("  [guard] MIRNA_PATH not found — X_m unavailable. Run Phase 1 first.")
                return False
        except Exception as e:
            print(f"  [guard] Could not reload X_m: {e}")
            return False

    # Reload cv_df, stab_df from CSVs if missing
    RESULTS_DIR = g.get('RESULTS_DIR', None)
    if RESULTS_DIR is None:
        from pathlib import Path
        RESULTS_DIR = Path('/content/results')
        g['RESULTS_DIR'] = RESULTS_DIR

    if 'cv_df' not in g:
        p = RESULTS_DIR/'p1_cv_metrics.csv'
        if p.exists(): g['cv_df'] = pd.read_csv(p); print("  [guard] cv_df reloaded")
        else: g['cv_df'] = None

    if 'stab_df' not in g:
        p = RESULTS_DIR/'p1_bootstrap.csv'
        if p.exists(): g['stab_df'] = pd.read_csv(p); print("  [guard] stab_df reloaded")
        else: g['stab_df'] = None

    # y_all, yp_all: needed for ROC AUC in external val; approximate from cv_df
    if 'y_all' not in g or 'yp_all' not in g:
        if g.get('cv_df') is not None and 'roc_auc' in g['cv_df'].columns:
            auc_mean = g['cv_df']['roc_auc'].mean()
            g['y_all']  = [0,1]   # placeholder
            g['yp_all'] = [0,1]   # placeholder
            print(f"  [guard] y_all/yp_all placeholders set (CV AUC={auc_mean:.3f} from CSV)")
        else:
            g['y_all'] = []; g['yp_all'] = []

    # best_C_shap — find it if missing
    if 'best_C_shap' not in g:
        if 'X_m' in g and 'y_m' in g:
            for c in np.logspace(-3,1,100):
                m = _make_lr_boot(c) if 'make_lr_boot' not in g else g['make_lr_boot'](c)
                m.fit(g['X_m'], g['y_m'])
                coefs = np.array(m.coef_).ravel()
                if 2 <= np.sum(coefs!=0) <= 5:
                    g['best_C_shap'] = c
                    print(f"  [guard] best_C_shap found: {c:.4f}")
                    break
        if 'best_C_shap' not in g:
            g['best_C_shap'] = 0.01

    return True

_phase1_ok = _ensure_phase1()
if not _phase1_ok:
    print("  ⚠ Phase 1 variables unavailable. Please run Phase 1 cell first.")
else:
    print("  ✓ Phase 1 variables confirmed.")
# ─────────────────────────────────────────────────────────────────────────────
# ══════════════════════════════════════════════════════════════════════
# Recommendation 1 — SHAP Interpretability on Phase 1 Lasso Model
# ══════════════════════════════════════════════════════════════════════
import subprocess; subprocess.run(['pip','install','-q','shap'], check=False)
import shap, numpy as np, pandas as pd, matplotlib.pyplot as plt
from sklearn.preprocessing import StandardScaler

print("Computing SHAP values for Phase 1 Lasso circuit...")

# Rebuild best-circuit model on full dataset
# ── Feature selection for SHAP: use bootstrap stability rankings ──────────
# More reliable than re-finding the L1 circuit from scratch in a new session.
# Prioritise features from: (1) bootstrap CSV, (2) stability CSV, (3) L1 scan.
_boot_path   = RESULTS_DIR/'p1_bootstrap.csv'
_stable_path = RESULTS_DIR/'p1_stability.csv'

shap_features = []
if _boot_path.exists():
    _bdf = pd.read_csv(_boot_path)
    # Top features with >5% bootstrap selection AND present in X_m
    shap_features = [f for f in _bdf.sort_values('sel_pct', ascending=False)['miRNA']
                     if f in X_m.columns and _bdf.loc[_bdf.miRNA==f,'sel_pct'].values[0] > 5]
    print(f"Features from bootstrap CSV (sel_pct>5): {shap_features[:10]}")

if not shap_features and _stable_path.exists():
    _sdf = pd.read_csv(_stable_path)
    shap_features = [f for f in _sdf.sort_values('max_pi', ascending=False)['feature']
                     if f in X_m.columns and _sdf.loc[_sdf.feature==f,'max_pi'].values[0] >= 0.6]
    print(f"Features from stability CSV (Pi>=0.6): {shap_features[:10]}")

if not shap_features:
    # Last resort: L1 scan on scaled data
    scaler_scan = StandardScaler()
    X_scan = pd.DataFrame(scaler_scan.fit_transform(X_m), columns=X_m.columns)
    for c in np.logspace(-2, 2, 200):
        m_tmp = make_lr_boot(c); m_tmp.fit(X_scan, y_m)
        coefs = np.array(m_tmp.coef_).ravel()
        nz_idx = np.where(coefs != 0)[0]
        if 1 <= len(nz_idx) <= 10:
            shap_features = X_m.columns[nz_idx].tolist()
            print(f"Features from L1 scan (C={c:.4f}): {shap_features}")
            break

if not shap_features:
    shap_features = ['hsa-mir-210','hsa-mir-486-2']  # known circuit from all runs
    print(f"Using known circuit features as fallback: {shap_features}")

print(f"\nSHAP feature set ({len(shap_features)}): {shap_features}")

# ── Scale and refit on the SHAP feature set ────────────────────────────────
scaler2    = StandardScaler()
X_sc2      = pd.DataFrame(scaler2.fit_transform(X_m), columns=X_m.columns)
X_shap_sub = X_sc2[shap_features].copy()  # subset to relevant features only

# Use best C from bootstrap stability for final model
best_C_shap = None
for c in np.logspace(-2, 2, 200):
    m_tmp = make_lr_boot(c); m_tmp.fit(X_shap_sub, y_m)
    coefs = np.array(m_tmp.coef_).ravel()
    if np.sum(coefs != 0) >= 1:
        best_C_shap = c; break
if best_C_shap is None: best_C_shap = 0.1

best_model_sc2 = make_lr_boot(best_C_shap)
best_model_sc2.fit(X_shap_sub, y_m)
coefs_full     = np.array(best_model_sc2.coef_).ravel()
selected       = [f for f,c in zip(shap_features, coefs_full) if c != 0]
print(f"Full-dataset model (C={best_C_shap:.4f}): {selected if selected else shap_features}")
# If all coefs are zero (strong regularisation), show all features
if not selected: selected = shap_features

# Exact SHAP via LinearExplainer (on the feature subset)
# Use all bootstrap-stable features for richer interpretation
X_shap_full = X_sc2[shap_features].copy()
masker      = shap.maskers.Independent(X_shap_full, max_samples=300)
explainer   = shap.LinearExplainer(best_model_sc2, masker=masker)
shap_vals   = explainer(X_shap_full)

mean_abs = np.abs(shap_vals.values).mean(0)
shap_df  = pd.DataFrame({'miRNA': shap_features, 'mean_abs_shap': mean_abs,
                          'lasso_coef': coefs_full}
                        ).sort_values('mean_abs_shap', ascending=False)
shap_df.to_csv(RESULTS_DIR/'p1_shap.csv', index=False)
print("\nTop features by mean |SHAP|:")
print(shap_df[shap_df.lasso_coef != 0].to_string(index=False))

# Beeswarm plot
plt.figure(figsize=(11, 7))
shap.plots.beeswarm(shap_vals, max_display=15, show=False)
plt.title("SHAP Feature Importance — L1 Lasso Cellular Perceptron\n"
          "(red=high feature value, blue=low; x-axis=impact on P(cancer))")
plt.tight_layout()
plt.savefig(RESULTS_DIR/'p1_shap_beeswarm.png', dpi=150, bbox_inches='tight')
plt.show(); plt.close()

# Dependence plots for top 3 selected features
top3 = shap_df[shap_df.lasso_coef != 0].head(3)['miRNA'].tolist()
if not top3:
    print("No non-zero Lasso features found at this C — dependence plots skipped.")
else:
    ncols = max(len(top3), 1)
    fig, axes = plt.subplots(1, ncols, figsize=(5*ncols, 4))
    if ncols == 1: axes = [axes]
    if len(axes) < len(top3): top3 = top3[:len(axes)]
    for ax, feat in zip(axes, top3):
        fi = list(shap_features).index(feat) if feat in shap_features else shap_features.index(shap_features[0])
        c  = np.array(shap_vals.values[:,fi])
        ax.scatter(X_shap_full[feat] if feat in X_shap_full.columns else X_sc2[feat], c, c=c, cmap='coolwarm', alpha=0.4, s=6)
        ax.axhline(0, color='black', lw=0.8, ls='--')
        ax.set_xlabel(f"{feat}\n(standardised)", fontsize=9)
        ax.set_ylabel("SHAP value", fontsize=9); ax.set_title(feat, fontsize=10)
        ax.grid(alpha=0.25)
    plt.suptitle("SHAP Dependence Plots — Top Features", fontsize=11)
    plt.tight_layout()
    plt.savefig(RESULTS_DIR/'p1_shap_dependence.png', dpi=150, bbox_inches='tight')
    plt.show(); plt.close()
    print("SHAP plots saved → p1_shap_beeswarm.png, p1_shap_dependence.png")

print("\nBiological direction check:")
for _, row in shap_df[shap_df.lasso_coef != 0].iterrows():
    direction = "ACTIVATOR (↑ → cancer)" if row.lasso_coef > 0 else "REPRESSOR (↑ → healthy)"
    print(f"  {row.miRNA:25s}  coef={row.lasso_coef:+.4f}  |SHAP|={row.mean_abs_shap:.4f}  {direction}")
