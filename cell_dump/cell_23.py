# CELL 23 [code] - 2400 chars
LOADS=jnp.linspace(0.1,1.5,25); DT=0.02

@jit
def burden_one(load,mir210,mir486,T=float(T_END),dt=DT):
    ha=mir210**HILL_N/(K_ACT**HILL_N+mir210**HILL_N)
    hc=mir210**HILL_N/((K_ACT*1.2)**HILL_N+mir210**HILL_N)
    hs=K_REP**HILL_N/(K_REP**HILL_N+mir486**HILL_N)
    gate=(1-(1-ha)*(1-hc))*hs
    R_avail=1.0/(1.0+load*4.0*RIB_KM/float(TOTAL_RIB))
    eff_a=ALPHA_MAX*gate*R_avail
    def step(P,_): return P+( eff_a-float(GAMMA)*P)*dt,P
    _,traj=lax.scan(step,jnp.float32(0.0),None,length=int(T/dt))
    return jnp.max(traj),(1-R_avail)*100

@jit
def sweep(loads,mir210,mir486): return vmap(lambda lf: burden_one(lf,mir210,mir486))(loads)

print("JAX vmap burden sweep...")
t0=time.time()
_=sweep(LOADS[:2],jnp.float32(C_MIR210),jnp.float32(C_MIR486))  # warmup
Pc_b,Rd_b=sweep(LOADS,jnp.float32(C_MIR210),jnp.float32(C_MIR486))
Ph_b,_   =sweep(LOADS,jnp.float32(H_MIR210),jnp.float32(H_MIR486))
print(f"Done in {time.time()-t0:.2f}s (JAX vmap)")
Pc_np=np.array(Pc_b); Ph_np=np.array(Ph_b); Rd_np=np.array(Rd_b); lf_np=np.array(LOADS)
intact=(Pc_np>=LETHAL_NM)&(Ph_np<LETHAL_NM)
print(f"Circuit intact at {intact.sum()}/{len(LOADS)} load fractions")
if intact.any(): print(f"Max safe load: {lf_np[intact].max():.2f}")
bd=pd.DataFrame({'load_frac':lf_np,'P_cancer':Pc_np,'P_healthy':Ph_np,'R_dep_pct':Rd_np,'intact':intact})
bd.to_csv(RESULTS_DIR/'advb_burden.csv',index=False)
fig,axes=plt.subplots(1,3,figsize=(17,5))
axes[0].plot(lf_np,Pc_np,lw=2,color='crimson',label='Cancer')
axes[0].plot(lf_np,Ph_np,lw=2,color='steelblue',label='Healthy')
axes[0].axhline(LETHAL_NM,color='black',linestyle='--'); axes[0].set_title('Peak Caspase-9 vs Load (JAX)')
axes[0].set_xlabel('Load fraction'); axes[0].legend(); axes[0].grid(alpha=0.3)
axes[1].plot(lf_np,Rd_np,lw=2,color='darkorange')
axes[1].axhline(80,color='red',linestyle='--',label='80% danger')
axes[1].set_title('Ribosome Depletion'); axes[1].set_xlabel('Load fraction'); axes[1].legend(); axes[1].grid(alpha=0.3)
axes[2].bar(lf_np,[1]*len(lf_np),color=['#2ecc71' if v else '#e74c3c' for v in intact],
            edgecolor='black',linewidth=0.4,width=0.055)
axes[2].set_title('Integrity Map (green=intact)'); axes[2].set_xlabel('Load fraction'); axes[2].set_yticks([])
plt.suptitle('Metabolic Burden - JAX vmap GPU',fontweight='bold',y=1.02)
plt.tight_layout(); plt.savefig(RESULTS_DIR/'advb_burden.png',dpi=120); plt.show(); plt.close()
