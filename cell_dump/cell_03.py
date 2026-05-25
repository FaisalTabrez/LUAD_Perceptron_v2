# CELL 03 [code] - 6897 chars
# Preprocessing
def derive_label(barcode):
    try:
        c = str(barcode).split('-')[3]
        if c.startswith('0'): return 1.0
        if c.startswith('1'): return 0.0
    except: pass
    return np.nan

def load_tcga(path=MIRNA_PATH, min_mean=1.0):
    df = pd.read_csv(path, sep='\t', index_col=0).T
    df['Target'] = [derive_label(i) for i in df.index]
    df = df.dropna(subset=['Target']).copy()
    df['Target'] = df['Target'].astype(int)
    cols = df.columns.drop('Target')
    df = df[cols[df[cols].mean()>=min_mean].tolist()+['Target']]
    X=df.drop(columns=['Target']); y=df['Target']
    print(f"Loaded {X.shape[0]} samples x {X.shape[1]} miRNAs")
    print(f"Cancer={int(y.sum())} Healthy={int((y==0).sum())}")
    return X, y

X_m, y_m = load_tcga()

# Backend selector
# cuML is used for the 5-fold CV (full dataset, fast).
# Bootstrap and stability loops use sklearn: cuML's QN solver loses convergence
# on bootstrap sub-samples (small N, severe imbalance) causing spurious warnings
# and incorrect feature selection.
if CUML:
    from cuml.linear_model import LogisticRegression as GPU_LR
    print("Using cuML GPU LogisticRegression for CV")
else:
    GPU_LR = None
    print("Using sklearn CPU LogisticRegression")

def make_lr_cv(C):
    """GPU-accelerated LR for full-dataset CV folds."""
    if CUML:
        return GPU_LR(penalty='l1',C=C,class_weight='balanced',max_iter=2000,
                      solver='qn',linesearch_max_iter=100)
    return LogisticRegression(penalty='l1',solver='liblinear',C=C,
                              class_weight='balanced',random_state=SEED,max_iter=2000)

def make_lr_boot(C):
    """sklearn LR for bootstrap/stability sub-samples (stable convergence)."""
    return LogisticRegression(penalty='l1',solver='liblinear',C=C,
                              class_weight='balanced',random_state=SEED,max_iter=2000)

def find_circuit(X, y, lo=2, hi=5, boot=False):
    """Find L1 sparse circuit. boot=True uses sklearn (stable on small samples)."""
    make = make_lr_boot if boot else make_lr_cv
    for c in np.logspace(-3, 1, 300):
        m = make(c)
        m.fit(X, y)
        coefs = np.array(m.coef_).ravel()
        nz = np.sum(coefs != 0)
        if lo <= nz <= hi:
            idx = np.where(coefs != 0)[0]
            return m, X.columns[idx].tolist(), coefs[idx], float(np.array(m.intercept_).ravel()[0])
    return None, [], [], 0.0

# 5-Fold CV
t0=time.time()
p1={'fold':[],'roc_auc':[],'sensitivity':[],'specificity':[],'f1':[],'accuracy':[],
    'tp':[],'tn':[],'fp':[],'fn':[],'circuit':[]}
y_all,yp_all=[],[]
skf=StratifiedKFold(n_splits=5,shuffle=True,random_state=SEED)
for fold,(tr,te) in enumerate(skf.split(X_m,y_m),1):
    Xtr,Xte=X_m.iloc[tr],X_m.iloc[te]; ytr,yte=y_m.iloc[tr],y_m.iloc[te]
    m,feats,_,_=find_circuit(Xtr,ytr)
    if m is None: print(f"  Fold {fold}: no circuit"); continue
    yp=np.array(m.predict(Xte)).ravel().astype(int)
    yte_np=np.array(yte).ravel().astype(int)
    yprob=np.array(m.predict_proba(Xte))[:,1].ravel()
    tn,fp,fn,tp=confusion_matrix(yte_np,yp).ravel()
    p1['fold'].append(fold); p1['roc_auc'].append(roc_auc_score(yte_np,yprob))
    p1['sensitivity'].append(recall_score(yte_np,yp,pos_label=1))
    p1['specificity'].append(recall_score(yte_np,yp,pos_label=0))
    p1['f1'].append(f1_score(yte_np,yp,pos_label=1))
    p1['accuracy'].append(accuracy_score(yte_np,yp))
    for k,v in [('tp',int(tp)),('tn',int(tn)),('fp',int(fp)),('fn',int(fn))]:
        p1[k].append(v)
    p1['circuit'].append(feats); y_all.extend(yte_np); yp_all.extend(yprob)
    print(f"  Fold {fold} | AUC={p1['roc_auc'][-1]:.4f} Sens={p1['sensitivity'][-1]:.4f} | {feats}")
cv_df=pd.DataFrame(p1)
print(f"Mean AUC: {cv_df.roc_auc.mean():.4f} +/- {cv_df.roc_auc.std():.4f}  [{time.time()-t0:.0f}s]")

# Plots
ya,ypa=np.array(y_all),np.array(yp_all)
fpr,tpr,_=roc_curve(ya,ypa); rv=auc(fpr,tpr)
fig,axes=plt.subplots(1,2,figsize=(13,5))
axes[0].plot(fpr,tpr,color='darkorange',lw=2,label=f'AUC={rv:.3f}')
axes[0].plot([0,1],[0,1],'k--',lw=1); axes[0].set_title('ROC - L1 Lasso (cuML GPU)')
axes[0].set_xlabel('FPR'); axes[0].set_ylabel('TPR'); axes[0].legend(); axes[0].grid(alpha=0.3)
cm=np.array([[cv_df.tn.sum(),cv_df.fp.sum()],[cv_df.fn.sum(),cv_df.tp.sum()]])
sns.heatmap(cm,annot=True,fmt='d',cmap='Blues',ax=axes[1],
            xticklabels=['Pred Healthy','Pred Cancer'],
            yticklabels=['True Healthy','True Cancer'])
axes[1].set_title('Aggregate Confusion Matrix')
plt.tight_layout(); plt.savefig(RESULTS_DIR/'p1_roc_confusion.png',dpi=120); plt.show(); plt.close()

# Bootstrap 1000x
print("\nBootstrap stability (1,000 resamplings)...")
t0=time.time()
rng_b=np.random.default_rng(SEED)
bfreq={m:0 for m in X_m.columns}; bwts={m:[] for m in X_m.columns}

for i in range(1000):
    idx=rng_b.choice(len(X_m),size=len(X_m),replace=True)

    # ADDED boot=True HERE! This forces it to use the stable scikit-learn solver
    _,feats,wts,_=find_circuit(X_m.iloc[idx],y_m.iloc[idx], boot=True)

    for f,w in zip(feats,wts): bfreq[f]+=1; bwts[f].append(w)
    if (i+1)%200==0: print(f"  {i+1}/1000  [{time.time()-t0:.0f}s]")

stab_df=pd.DataFrame([{'miRNA':m,'sel_pct':round(bfreq[m]/10,2),
    'mean_w':round(np.nanmean(bwts[m]) if bwts[m] else 0,4)} for m in X_m.columns]
    ).sort_values('sel_pct',ascending=False)

print(f"Bootstrap done[{time.time()-t0:.0f}s]  Top features:")
print(stab_df.head(10).to_string(index=False))
stab_df.to_csv(RESULTS_DIR/'p1_bootstrap.csv',index=False)

# Stability selection
print("\nStabl-style stability selection (300 sub-samples)...")
t0=time.time()
N_SS=300; N_NOISE=50; C_SS=np.logspace(-3,1,25); STAB_THR=0.6
rng_ss=np.random.default_rng(SEED)
n_aug=len(X_m); n_sub=int(n_aug*0.5)
noise=pd.DataFrame(rng_ss.standard_normal((n_aug,N_NOISE)),
    columns=[f'__n{i}__' for i in range(N_NOISE)],index=X_m.index)
X_aug=pd.concat([X_m,noise],axis=1); all_f=X_aug.columns.tolist()
sel=np.zeros((len(all_f),len(C_SS)),dtype=np.float32)
for s in range(N_SS):
    Xs,ys=resample(X_aug,y_m,replace=False,n_samples=n_sub,stratify=y_m,random_state=SEED+s)
    for ci,c in enumerate(C_SS):
        mm=make_lr_boot(c); mm.fit(Xs,ys)
        sel[:,ci]+=(np.array(mm.coef_).ravel()!=0).astype(np.float32)
    if (s+1)%100==0: print(f"  {s+1}/{N_SS}  [{time.time()-t0:.0f}s]")
Pi=sel/N_SS; max_pi=Pi.max(axis=1)
is_real=np.array([not f.startswith('__n') for f in all_f])
stable=(max_pi>=STAB_THR)&is_real
stable_df=pd.DataFrame({'feature':all_f,'max_pi':max_pi,'stable':stable})
stable_df=stable_df[stable_df.feature.apply(lambda x: not x.startswith('__n'))].sort_values('max_pi',ascending=False)
conf=stable_df[stable_df.stable]
print(f"Stability done [{time.time()-t0:.0f}s]  Confirmed stable biomarkers: {len(conf)}")
if len(conf): print(conf[['feature','max_pi']].to_string(index=False))
stable_df.to_csv(RESULTS_DIR/'p1_stability.csv',index=False)
