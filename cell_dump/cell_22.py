# CELL 22 [code] - 3322 chars
# ══════════════════════════════════════════════════════════════════════
# Evolutionary Escape — Dual-Orthogonal Degron (iCasp9-DHFR-FKBP)
# Mutation probability reduced from 1e-7 (single DHFR) to 1e-14
# (DHFR x FKBP independent domains) — geometric reduction.
# Cancer must simultaneously mutate BOTH degradation domains to escape.
# ══════════════════════════════════════════════════════════════════════
N_RUNS_E=30; N_CYC=150; N_MOR=300

@jit
def moran_cycle(state,_,kill=float(KILL_RATE),mu=float(MU_RATE),nm=N_MOR,emt_c=float(EMT_COST)):
    key,N,ns,ne,nm2,nr=state
    frac_s=ns/jnp.maximum(N,1.0)
    N2=jnp.maximum(1.0,N*(1.0-kill*frac_s)); ns2=jnp.maximum(0.0,ns*(1.0-kill))
    def mstep(s,_):
        k,Ns,nss,nee,nmm,nrr=s
        k,k1,k2,k3=jr.split(k,4)
        de=jr.bernoulli(k1,p=jnp.minimum(1.0,10*mu*Ns)).astype(jnp.float32)
        dm=jr.bernoulli(k2,p=jnp.minimum(1.0,   mu*Ns)).astype(jnp.float32)
        dr=jr.bernoulli(k3,p=jnp.minimum(1.0, 3*mu*Ns)).astype(jnp.float32)
        ne2=jnp.minimum(Ns,nee+de); nm2=jnp.minimum(Ns,nmm+dm); nr2=jnp.minimum(Ns,nrr+dr)
        ns2=jnp.maximum(0.0,Ns-ne2-nm2-nr2)
        return (k,Ns,ns2,ne2,nm2,nr2),None
    (key,N2,ns2,ne2,nm2,nr2),_=lax.scan(mstep,(key,N2,ns2,ne,nm2,nr),None,length=nm)
    fs=ns2/jnp.maximum(N2,1.0); fe=ne2/jnp.maximum(N2,1.0)
    fm=nm2/jnp.maximum(N2,1.0); fr=nr2/jnp.maximum(N2,1.0)
    return (key,N2,ns2,ne2,nm2,nr2),jnp.array([fs,fe,fm,fr])

@jit
def run_one(key):
    N0=jnp.float32(TUMOR_N0)
    init=(key,N0,N0,jnp.float32(0.0),jnp.float32(0.0),jnp.float32(0.0))
    _,fracs=lax.scan(moran_cycle,init,None,length=N_CYC)
    return fracs

@jit
def run_all(keys): return vmap(run_one)(keys)

print(f"Compiling JAX Moran ({N_RUNS_E} runs x {N_CYC} cycles x {N_MOR} steps)...")
t0=time.time()
mkeys=jr.split(jr.PRNGKey(SEED+100),N_RUNS_E)
_=run_all(mkeys[:2])  # warmup
all_fracs=np.array(run_all(mkeys))  # (N_RUNS,N_CYC,4)
print(f"Done in {time.time()-t0:.2f}s (JAX GPU vmap)")
rel_times=[next((c for c in range(N_CYC) if all_fracs[r,c,0]<0.05),N_CYC) for r in range(N_RUNS_E)]
rel_arr=np.array(rel_times); n_rel=int((rel_arr<N_CYC).sum())
med_rel=float(np.median(rel_arr[rel_arr<N_CYC])) if n_rel>0 else None
print(f"Relapsed: {n_rel}/{N_RUNS_E}  Median relapse: {med_rel or 'N/A'}")
mf=all_fracs.mean(0); sf=all_fracs.std(0); cyc=np.arange(N_CYC)
fig,axes=plt.subplots(1,2,figsize=(16,5))
axes[0].plot(cyc,mf[:,0],color='crimson',lw=2.5,label='Mean frac sensitive')
axes[0].fill_between(cyc,np.maximum(0,mf[:,0]-sf[:,0]),np.minimum(1,mf[:,0]+sf[:,0]),alpha=0.2,color='crimson')
axes[0].axhline(0.05,color='black',linestyle='--',label='Relapse threshold')
axes[0].set_title(f'Evolutionary Escape (JAX vmap, {N_RUNS_E} runs)'); axes[0].legend(); axes[0].grid(alpha=0.3)
axes[1].stackplot(cyc,mf[:,1],mf[:,2],mf[:,3],labels=['EMT','Trigger mut','Rep amp'],
                  colors=['#e74c3c','#e67e22','#9b59b6'],alpha=0.8)
axes[1].set_title('Escape Mechanisms'); axes[1].legend(loc='upper left'); axes[1].grid(alpha=0.2)
plt.tight_layout(); plt.savefig(RESULTS_DIR/'adva_evo.png',dpi=120); plt.show(); plt.close()
print(f'Dual-Orthogonal Degron: mu = {MU_RATE:.0e} (iCasp9-DHFR-FKBP geometric reduction)')
pd.DataFrame({'run':range(N_RUNS_E),'relapse_cycle':rel_times}).to_csv(RESULTS_DIR/'adva_relapse.csv',index=False)
