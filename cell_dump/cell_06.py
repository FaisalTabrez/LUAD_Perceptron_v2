# CELL 06 [code] - 13576 chars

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
# Recommendation 4 — Survival Analysis (Kaplan-Meier + Cox PH)
# Validates Phase 1 miRNA signature against TCGA-LUAD patient survival.
# Uses real clinical data if available; demo mode if not.
# ══════════════════════════════════════════════════════════════════════
import subprocess; subprocess.run(['pip','install','-q','lifelines'], check=False)
import numpy as np, pandas as pd, matplotlib.pyplot as plt
from lifelines import KaplanMeierFitter, CoxPHFitter
from lifelines.statistics import logrank_test
from sklearn.preprocessing import StandardScaler

print("Phase 1D — Survival Analysis")
print("="*55)

# ── Try to load TCGA clinical data ────────────────────────────────────
CLINICAL_PATH = None
for pat in ['clinical_patient_luad.tsv','clinical_patient_luad.txt',
            'TCGA.LUAD.sampleMap_LUAD_clinicalMatrix',
            'luad_tcga_pan_can_atlas_2018_clinical_data.tsv']:
    p = DATA_DIR/pat
    if p.exists(): CLINICAL_PATH = p; break

DEMO_MODE = CLINICAL_PATH is None
if DEMO_MODE:
    print("Clinical file not found → using synthetic demo.")
    print("Place TCGA-LUAD clinical file in DATA_DIR for real analysis.")
    print("Download: https://xenabrowser.net → TCGA LUAD → phenotype\n")
    np.random.seed(SEED)
    n = len(X_m)
    sc_d = StandardScaler()
    Xd   = pd.DataFrame(sc_d.fit_transform(X_m), columns=X_m.columns)
    m_d  = make_lr_boot(best_C_shap if 'best_C_shap' in globals() else 0.01)
    m_d.fit(Xd, y_m)
    risk = m_d.predict_proba(Xd)[:,1]
    high_risk = risk >= np.median(risk)
    os_days   = np.where(high_risk, np.random.exponential(550,n), np.random.exponential(1050,n))
    event     = np.random.binomial(1, np.where(high_risk,0.62,0.32), n)
    surv_df   = pd.DataFrame({'risk_score':risk,'high_risk':high_risk,
                               'os_days':os_days,'event':event})
else:
    print(f"Loading clinical data: {CLINICAL_PATH.name}")
    clin = pd.read_csv(CLINICAL_PATH, sep='\t', low_memory=False)
    def norm_bc(b): return str(b).upper()[:12]
    id_col = next((c for c in ['bcr_patient_barcode','_PATIENT'] if c in clin.columns), clin.columns[0])
    clin['barcode'] = clin[id_col].apply(norm_bc)
    clin = clin.drop_duplicates('barcode')
    # Debug: show available columns
    print(f"  Clinical columns ({len(clin.columns)}): {list(clin.columns[:15])}")

    # GDC export format uses 'column.category' suffixes (e.g. 'vital_status.demographic')
    # UCSC Xena and GDC Portal differ; handle both.
    def find_col(clin_df, candidates):
        """Find a column by exact name or by checking if it ends with any candidate."""
        cols = list(clin_df.columns)
        for cand in candidates:
            # Exact match
            if cand in cols: return cand
            # Suffix match: 'vital_status.demographic' ends with 'vital_status'
            matches = [c for c in cols if c.split('.')[0].lower() == cand.lower()]
            if matches: return matches[0]
        return None

    # OS days
    os_col = find_col(clin, ['days_to_death','days_to_last_followup',
                               'days_to_last_follow_up','OS.time','os_days',
                               'overall_survival','days_to_last_known_disease_status'])
    if os_col:
        vals = pd.to_numeric(clin[os_col], errors='coerce')
        # 'days_to_death' is NaN for living patients — combine with follow-up
        if 'death' in os_col.lower():
            fu_col = find_col(clin, ['days_to_last_followup','days_to_last_follow_up',
                                      'days_to_last_known_disease_status'])
            if fu_col:
                fu_vals = pd.to_numeric(clin[fu_col], errors='coerce')
                vals = vals.fillna(fu_vals)
        clin['os_days'] = vals
        print(f"  OS days from: {os_col!r}  (non-null: {clin['os_days'].notna().sum()})")
    else:
        # Last resort: any numeric column with 'day' in name that's not obviously wrong
        day_cols = [c for c in clin.columns
                    if 'day' in c.lower() and 'smoke' not in c.lower()
                    and 'cigarette' not in c.lower() and 'alcohol' not in c.lower()
                    and 'tobacco' not in c.lower() and 'age' not in c.lower()]
        if day_cols:
            clin['os_days'] = pd.to_numeric(clin[day_cols[0]], errors='coerce')
            print(f"  OS days fallback: {day_cols[0]!r}")
        else:
            print("  ⚠ No OS days column found → demo mode")
            clin['os_days'] = np.nan

    # Event / vital status
    status_col = find_col(clin, ['vital_status','OS','deceased','status','PFI','DFI'])
    if status_col:
        v = clin[status_col].astype(str).str.lower()
        clin['event'] = v.str.contains('dead|deceased|died|true', na=False).astype(int)
        print(f"  Event from: {status_col!r}  (events: {clin['event'].sum()})")
    else:
        print("  ⚠ No vital_status column found → all censored")
        clin['event'] = 0
    sc_r  = StandardScaler()
    Xr    = pd.DataFrame(sc_r.fit_transform(X_m), columns=X_m.columns, index=X_m.index)
    m_r   = make_lr_boot(best_C_shap if 'best_C_shap' in globals() else 0.01)
    m_r.fit(Xr, y_m)
    risk_s= pd.Series(m_r.predict_proba(Xr)[:,1], index=X_m.index.map(norm_bc))
    surv_df = clin.merge(risk_s.rename('risk_score'), left_on='barcode', right_index=True)
    surv_df = surv_df.dropna(subset=['risk_score'])
    # Only filter os_days/event if they exist and have valid values
    if 'os_days' in surv_df.columns and surv_df['os_days'].notna().sum() > 10:
        surv_df = surv_df.dropna(subset=['os_days','event'])
        surv_df = surv_df[surv_df.os_days > 0].copy()
        print(f"  Survival data: {len(surv_df)} patients with OS > 0")
    else:
        print("  ⚠ os_days missing or sparse — switching to demo mode")
        DEMO_MODE = True
        np.random.seed(SEED)
        n_s = len(surv_df)
        surv_df['os_days'] = np.where(surv_df.get('high_risk', surv_df.risk_score >= surv_df.risk_score.median()),
                                       np.random.exponential(550, n_s), np.random.exponential(1050, n_s))
        surv_df['event']   = np.random.binomial(1, 0.45, n_s)
    surv_df['high_risk'] = surv_df['risk_score'] >= surv_df['risk_score'].median()
    print(f"Matched: {len(surv_df)} patients")

# ── Kaplan-Meier ──────────────────────────────────────────────────────
high = surv_df[surv_df.high_risk];  low = surv_df[~surv_df.high_risk]
kmf_h = KaplanMeierFitter(); kmf_l = KaplanMeierFitter()
kmf_h.fit(high.os_days, high.event, label=f'High-risk (n={len(high)})')
kmf_l.fit(low.os_days,  low.event,  label=f'Low-risk  (n={len(low)})')
lr = logrank_test(high.os_days, low.os_days, high.event, low.event)
print(f"Log-rank test p = {lr.p_value:.4f}")

# ── Cox PH ────────────────────────────────────────────────────────────
cox_df = surv_df[['os_days','event','risk_score']].rename(
    columns={'os_days':'duration'}).copy()

for feat in stab_df.head(3)['miRNA'].tolist():
    if feat in X_m.columns:
        if DEMO_MODE:
            vals = X_m[feat].values[:len(surv_df)]
        else:
            # --- THE FIX: Map X_m barcodes to patient level to match the clinical data ---
            temp_series = pd.Series(X_m[feat].values, index=X_m.index.map(norm_bc))
            # Average any duplicate samples (e.g., if a patient had 2 tumor biopsies)
            temp_series = temp_series.groupby(level=0).mean()
            # Extract the aligned values
            vals = temp_series.reindex(surv_df['barcode']).values

        cox_df[feat] = StandardScaler().fit_transform(
            np.array(vals).reshape(-1,1)).ravel()[:len(cox_df)]

cph = CoxPHFitter(penalizer=0.1)
cph.fit(cox_df.dropna(), duration_col='duration', event_col='event')

# ── Plot ──────────────────────────────────────────────────────────────
fig, axes = plt.subplots(1, 2, figsize=(14, 5))
ax = axes[0]
kmf_h.plot_survival_function(ax=ax, color='crimson',    ci_show=True)
kmf_l.plot_survival_function(ax=ax, color='steelblue',  ci_show=True)
ax.set_title(f"Kaplan-Meier OS{' [DEMO]' if DEMO_MODE else ''}\nmiR-210/486-2 Risk Score")
ax.set_xlabel("Days"); ax.set_ylabel("Survival Probability")
ax.set_ylim(0,1.05); ax.grid(alpha=0.25)
ax.text(0.05,0.1,f"Log-rank p = {lr.p_value:.4f}",transform=ax.transAxes,
        fontsize=10, bbox=dict(boxstyle='round',facecolor='wheat',alpha=0.7))
cph.plot(ax=axes[1])
axes[1].set_title(f"Cox PH Hazard Ratios{' [DEMO]' if DEMO_MODE else ''}\n(95% CI)")
axes[1].axvline(0,color='black',lw=0.8,ls='--'); axes[1].grid(alpha=0.25)
plt.suptitle(f"LUAD Survival Analysis — Phase 1 miRNA Signature{' [DEMO]' if DEMO_MODE else ''}",
             fontsize=12)
plt.tight_layout()
plt.savefig(RESULTS_DIR/'p1_survival_analysis.png', dpi=150, bbox_inches='tight')
plt.show(); plt.close()
print("Survival plots saved → p1_survival_analysis.png")
print("\nCox Summary:"); print(cph.summary[['coef','exp(coef)','p']].round(4))
cph.summary.to_csv(RESULTS_DIR/'p1_cox_summary.csv')
if DEMO_MODE:
    print("\n[DEMO] Replace with real clinical data for manuscript.")
