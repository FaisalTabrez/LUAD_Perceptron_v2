# CELL 08 [code] - 2614 chars
def eff_prod(mir210,mir486):
    ha=mir210**HILL_N/(K_ACT**HILL_N+mir210**HILL_N)
    hr=K_REP**HILL_N/(K_REP**HILL_N+mir486**HILL_N)
    return ALPHA_MAX*ha*hr*MOL_PER_NM

LETHAL_F=float(LETHAL_MOL)

@jit
def gillespie_one(key,lam,gamma=float(GAMMA),t_end=float(G_T_END),lethal=LETHAL_F):
    init=(key,jnp.float32(0.0),jnp.float32(0.0),jnp.float32(0.0),jnp.bool_(False))
    def cond(s): _,t,_,_,_=s; return t<t_end
    def body(s):
        k,t,P,peak,cross=s
        at=lam+gamma*P; k,k1,k2=jr.split(k,3)
        dt=-jnp.log(jr.uniform(k1))/jnp.maximum(at,1e-10)
        t2=t+dt
        fire_p=jr.uniform(k2)*at<lam
        P2=jnp.where(fire_p,P+1.0,jnp.maximum(0.0,P-1.0))
        return (k,t2,P2,jnp.maximum(peak,P2),(cross|(P2>=lethal)))
    _,_,_,peak,cross=lax.while_loop(cond,body,init)
    return peak,cross

@jit
def gillespie_batch_jax(keys,lam): return vmap(lambda k: gillespie_one(k,lam))(keys)

def run_gillespie(cell_type,n=G_TRIALS):
    mir210=H_MIR210 if cell_type=='healthy' else C_MIR210
    mir486=H_MIR486 if cell_type=='healthy' else C_MIR486
    lam=jnp.float32(eff_prod(mir210,mir486))
    ss_nM=(float(lam)/GAMMA)/MOL_PER_NM
    print(f"\n[{cell_type}] ODE SS: {ss_nM:.1f} nM | Lethal: {LETHAL_NM} nM ({LETHAL_MOL} molecules)")
    t0=time.time()
    master_key=jr.PRNGKey(SEED)
    keys=jr.split(master_key,n)
    _=gillespie_batch_jax(keys[:4],lam)  # warmup compile
    peaks,crossings=gillespie_batch_jax(keys,lam)
    peaks_np=np.array(peaks); cross_np=np.array(crossings)
    gpu_t=time.time()-t0
    p_lethal=float(cross_np.mean())
    peaks_nM=peaks_np/MOL_PER_NM
    print(f"Done in {gpu_t:.2f}s  P(lethal)={p_lethal:.4%}  Mean peak={peaks_nM.mean():.1f} nM  Max={peaks_nM.max():.1f} nM")
    clr='steelblue' if cell_type=='healthy' else 'crimson'
    fig,ax=plt.subplots(figsize=(9,4))
    ax.hist(peaks_nM,bins=80,color=clr,alpha=0.75,edgecolor='black',density=True)
    ax.axvline(LETHAL_NM,color='black',linestyle='--',lw=2,label=f'Lethal ({LETHAL_NM} nM)')
    ax.axvline(ss_nM,color='darkgreen',linestyle=':',lw=1.5,label=f'ODE SS ({ss_nM:.1f} nM)')
    ax.set_title(f'Gillespie SSA - {cell_type.capitalize()} ({n:,} traj, JAX GPU)  P(lethal)={p_lethal:.4%}')
    ax.set_xlabel('Peak Caspase-9 (nM)'); ax.legend(); ax.grid(alpha=0.3)
    plt.tight_layout(); plt.savefig(RESULTS_DIR/f'p2b_gillespie_{cell_type}.png',dpi=120)
    plt.show(); plt.close()
    return p_lethal

print("Compiling JAX Gillespie kernel (first call ~30s)...")
ph=run_gillespie('healthy'); pc=run_gillespie('cancer')
print(f"\nSAFETY SUMMARY  Healthy P(lethal)={ph:.4%}  Cancer P(lethal)={pc:.4%}")
