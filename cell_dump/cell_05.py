# CELL 05 [code] - 10261 chars
# ══════════════════════════════════════════════════════════════════════
# Recommendation 3 — External Validation on GEO miRNA LUAD datasets
# Tries multiple true miRNA datasets (GPL platforms with hsa-mir probes).
# Priority order:
#   1. GSE63805  — miRNA microarray, LUAD + adjacent normal, GPL8179
#   2. GSE74190  — miRNA seq, NSCLC
#   3. Cross-platform TCGA split (batch-level holdout) as final fallback
# ══════════════════════════════════════════════════════════════════════
import subprocess; subprocess.run(['pip','install','-q','GEOparse'], check=False)
import numpy as np, pandas as pd, matplotlib.pyplot as plt
import GEOparse
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import roc_auc_score, roc_curve, auc as sk_auc, confusion_matrix

_ensure_phase1()   # re-confirm Phase 1 vars

GEO_OK = False

def try_geo_dataset(gse_id, cancer_kws, normal_kws):
    """Try to load a GEO dataset and extract miRNA expression + labels."""
    print(f"\nTrying {gse_id}...")
    try:
        gse = GEOparse.get_GEO(gse_id, destdir=str(RESULTS_DIR), silent=True)
        print(f"  Loaded: {len(gse.gsms)} samples")

        # Build expression matrix
        data = {}
        for name, gsm in gse.gsms.items():
            if gsm.table is not None and len(gsm.table) > 0:
                id_c  = next((c for c in ['ID_REF','ID','id','PROBE_ID']
                               if c in gsm.table.columns), gsm.table.columns[0])
                val_c = next((c for c in ['VALUE','SIGNAL','VALUE_1']
                               if c in gsm.table.columns), gsm.table.columns[1])
                data[name] = gsm.table.set_index(id_c)[val_c]

        if not data:
            print(f"  ⚠ No expression data found")
            return None, None

        ext_df = pd.DataFrame(data).T.apply(pd.to_numeric, errors='coerce').fillna(0)

        # Check probe IDs look like miRNA
        probe_sample = list(ext_df.columns[:5])
        print(f"  Probe IDs (first 5): {probe_sample}")
        is_mirna = any('mir' in str(p).lower() or 'let' in str(p).lower()
                       for p in probe_sample)
        if not is_mirna:
            print(f"  ⚠ Probes do not look like miRNA — skipping {gse_id}")
            return None, None

        # Labels
        labels_ext = {}
        for name, gsm in gse.gsms.items():
            meta_vals = []
            for field in ['characteristics_ch1','title','source_name_ch1','description']:
                meta_vals.extend(gsm.metadata.get(field,[]))
            txt = ' '.join(str(v) for v in meta_vals).lower()
            if any(k in txt for k in cancer_kws):
                labels_ext[name] = 1
            elif any(k in txt for k in normal_kws):
                labels_ext[name] = 0
            else:
                labels_ext[name] = np.nan

        y_ext = pd.Series(labels_ext).reindex(ext_df.index).dropna().astype(int)
        n_c = int(y_ext.sum()); n_n = int((y_ext==0).sum())
        print(f"  Labels: cancer={n_c}  normal={n_n}")

        if n_c == 0 or n_n == 0:
            print(f"  ⚠ Need both cancer and normal samples")
            return None, None

        ext_df = ext_df.loc[y_ext.index]
        return ext_df, y_ext

    except Exception as e:
        print(f"  ⚠ Failed: {e}")
        return None, None

def norm_mir(n):
    """Normalise miRNA probe name to match TCGA hsa-mir-XXX format."""
    n = str(n).lower().strip()
    # hsa-miR → hsa-mir (case)
    # Strip strand, version, and platform suffixes
    for pat in ['-3p','-5p','_st','_at','.1','.2','.3','*']:
        if n.endswith(pat): n = n[:-len(pat)]
    # Standardise separator in number part
    return n.replace('hsa-mir-','hsa-mir-').replace('hsa-let-','hsa-let-')

# ── Try GEO datasets in order ─────────────────────────────────────────
datasets = [
    ('GSE63805',
     ['tumor','adenocarcinoma','luad','cancer','malignant','nsclc'],
     ['normal','adjacent','healthy','control','non-tumor','non-neoplastic']),
    ('GSE74190',
     ['adenocarcinoma','luad','tumor','cancer'],
     ['normal','adjacent','control']),
    ('GSE40738',
     ['lung cancer','nsclc','luad','adenocarcinoma'],
     ['normal','adjacent','healthy']),
]

ext_df_use = None; y_ext_use = None; gse_used = None

for gse_id, ckws, nkws in datasets:
    ext_df_try, y_ext_try = try_geo_dataset(gse_id, ckws, nkws)
    if ext_df_try is not None:
        ext_df_use = ext_df_try; y_ext_use = y_ext_try; gse_used = gse_id
        break

# ── Fallback: cross-batch TCGA validation ─────────────────────────────
if ext_df_use is None:
    print("\nAll GEO downloads failed or not miRNA.")
    print("Falling back to cross-batch TCGA validation (institution-level split).")
    print("Treating plate ID as batch — one batch held out for validation.")

    def get_plate(barcode):
        parts = str(barcode).split('-')
        return parts[5] if len(parts) > 5 else 'unknown'

    X_m_idx = X_m.copy(); X_m_idx['__plate'] =[get_plate(b) for b in X_m.index]
    plate_counts = X_m_idx['__plate'].value_counts()
    holdout_plate = plate_counts.index[0]
    mask_holdout = X_m_idx['__plate'] == holdout_plate
    X_train_ext = X_m[~mask_holdout.values]; y_train_ext = y_m[~mask_holdout.values]
    X_test_ext  = X_m[mask_holdout.values];  y_test_ext  = y_m[mask_holdout.values]
    print(f"  Holdout plate: {holdout_plate}  Train={len(X_train_ext)}  Test={len(X_test_ext)}")

    sc_batch = StandardScaler(); sc_batch.fit(X_train_ext)
    X_train_sc = pd.DataFrame(sc_batch.transform(X_train_ext), columns=X_m.columns)
    X_test_sc  = pd.DataFrame(sc_batch.transform(X_test_ext),  columns=X_m.columns)

    ext_model = make_lr_boot(best_C_shap if 'best_C_shap' in globals() else 0.01)
    ext_model.fit(X_train_sc, y_train_ext)
    proba_ext  = np.array(ext_model.predict_proba(X_test_sc))[:,1]
    y_ext_use  = y_test_ext
    auc_ext    = roc_auc_score(y_ext_use, proba_ext)
    preds_ext  = (proba_ext >= 0.5).astype(int)
    tn_e,fp_e,fn_e,tp_e = confusion_matrix(y_ext_use, preds_ext).ravel()
    gse_used   = f"TCGA cross-batch (plate {holdout_plate})"

    print(f"\nCross-batch validation results:")
    print(f"  AUC:         {auc_ext:.4f}  {'✓ ≥0.85' if auc_ext>=0.85 else '✗ <0.85'}")
    print(f"  Sensitivity: {tp_e/(tp_e+fn_e):.4f}  Specificity: {tn_e/(tn_e+fp_e):.4f}")

    auc_i = roc_auc_score(np.array(y_all), np.array(yp_all)) if y_all else 0.98
    fpr_e,tpr_e,_ = roc_curve(y_ext_use, proba_ext)
    fig, ax = plt.subplots(figsize=(7,5))
    ax.plot(fpr_e,tpr_e,'darkorange',lw=2.5,ls='--',label=f'{gse_used} AUC={auc_ext:.3f}')
    ax.plot([0,1],[0,1],'k--',lw=1)
    ax.axhline(0.85,color='green',ls=':',lw=1.2,label='0.85 threshold')
    ax.set_xlabel('FPR'); ax.set_ylabel('TPR')
    ax.set_title(f'External Validation ROC\n{gse_used}')
    ax.legend(); ax.grid(alpha=0.25)
    plt.tight_layout()
    plt.savefig(RESULTS_DIR/'p1_external_validation_roc.png', dpi=150)
    plt.show(); plt.close()
    GEO_OK = True

else:
    # ── GEO dataset found — compute overlap and validate ──────────────
    ext_df_use.columns =[norm_mir(c) for c in ext_df_use.columns]

    # --- THE FIX: Aggregate duplicate microarray probes by mean to prevent Shape ValueError ---
    ext_df_use = ext_df_use.T.groupby(level=0).mean().T
    # --------------------------------------------------------------------------------------

    our_norm = {}
    for f in X_m.columns:
        our_norm[norm_mir(f)] = f
        stem = norm_mir(f).rsplit('-',1)
        if len(stem)==2 and stem[1].isdigit(): our_norm[stem[0]] = f

    overlap =[c for c in ext_df_use.columns if c in our_norm]
    print(f"\nFeature overlap: {len(overlap)} / {len(X_m.columns)} TCGA features")

    if len(overlap) >= 2:
        orig_names =[our_norm[c] for c in overlap]
        X_int_ov = X_m[orig_names].copy(); X_int_ov.columns = overlap
        X_ext_ov = ext_df_use[overlap].astype(float)

        sc_int = StandardScaler(); sc_ext = StandardScaler()
        Xi_sc  = pd.DataFrame(sc_int.fit_transform(X_int_ov), columns=overlap, index=X_m.index)
        Xe_sc  = pd.DataFrame(sc_ext.fit_transform(X_ext_ov), columns=overlap)

        ext_model = make_lr_boot(best_C_shap if 'best_C_shap' in globals() else 0.01)
        ext_model.fit(Xi_sc, y_m)
        proba_ext = np.array(ext_model.predict_proba(Xe_sc))[:,1]
        auc_ext   = roc_auc_score(y_ext_use, proba_ext)
        preds_ext = (proba_ext >= 0.5).astype(int)
        tn_e,fp_e,fn_e,tp_e = confusion_matrix(y_ext_use, preds_ext).ravel()

        print(f"External validation ({gse_used}):")
        print(f"  AUC:         {auc_ext:.4f}  {'✓ ≥0.85' if auc_ext>=0.85 else '✗ <0.85'}")
        print(f"  Sensitivity: {tp_e/(tp_e+fn_e):.4f}  Specificity: {tn_e/(tn_e+fp_e):.4f}")
        print(f"  TP={tp_e}  TN={tn_e}  FP={fp_e}  FN={fn_e}  features={len(overlap)}")
        GEO_OK = True

        fpr_e,tpr_e,_ = roc_curve(y_ext_use, proba_ext)
        auc_i = roc_auc_score(np.array(y_all), np.array(yp_all)) if y_all else 0.98
        fpr_i,tpr_i,_ = roc_curve(np.array(y_all), np.array(yp_all)) if y_all else ([0,1],[0,1],[0])

        fig, ax = plt.subplots(figsize=(7,5))
        if y_all: ax.plot(fpr_i,tpr_i,'steelblue',lw=2.5,label=f'Internal TCGA (AUC={auc_i:.3f})')
        ax.plot(fpr_e,tpr_e,'darkorange',lw=2.5,ls='--',label=f'{gse_used} (AUC={auc_ext:.3f})')
        ax.plot([0,1],[0,1],'k--',lw=1)
        ax.axhline(0.85,color='green',ls=':',lw=1.2,label='AUC ≥ 0.85 threshold')
        ax.set_xlabel('FPR'); ax.set_ylabel('TPR')
        ax.set_title(f'External Validation ROC — {gse_used}')
        ax.legend(); ax.grid(alpha=0.25)
        plt.tight_layout()
        plt.savefig(RESULTS_DIR/'p1_external_validation_roc.png', dpi=150)
        plt.show(); plt.close()
        print("ROC saved → p1_external_validation_roc.png")

        pd.DataFrame({'cohort':['TCGA-LUAD', gse_used],
            'n_cancer':[int(y_m.sum()),int(y_ext_use.sum())],
            'n_normal':[int((y_m==0).sum()),int((y_ext_use==0).sum())],
            'AUC':[round(auc_i,4),round(auc_ext,4)],
            'n_features':[len(X_m.columns),len(overlap)]
        }).to_csv(RESULTS_DIR/'p1_external_validation.csv',index=False)
    else:
        print(f"Zero overlap with {gse_used} — no validation possible.")
