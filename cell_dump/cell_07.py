# CELL 07 [code] - 2627 chars
@jit
def ode_euler_jax(mir210,mir486,alpha,gamma,Ka,Kr,n=float(HILL_N),
                  T=float(T_END),dt=0.01):
    h_act=mir210**n/(Ka**n+mir210**n)
    h_rep=Kr**n/(Kr**n+mir486**n)
    prod=alpha*h_act*h_rep
    def step(P,_): dP=prod-gamma*P; return P+dP*dt,P
    _,traj=lax.scan(step,jnp.float32(0.0),None,length=int(T/dt))
    return jnp.max(traj)

@jit
def mc_vmap(alphas,gammas,Kas,Krs,mir210,mir486):
    return vmap(lambda a,g,ka,kr: ode_euler_jax(mir210,mir486,a,g,ka,kr))(alphas,gammas,Kas,Krs)

print("Compiling JAX Monte Carlo ODE...")
t0=time.time()
key=jr.PRNGKey(SEED); k1,k2,k3,k4=jr.split(key,4)
def perturb(k,v,n=MC_TRIALS):
    return jnp.float32(v)*(1+jax.random.uniform(k,shape=(n,),minval=-NOISE_PCT,maxval=NOISE_PCT))
aA=perturb(k1,ALPHA_MAX); aG=perturb(k2,GAMMA); aKa=perturb(k3,K_ACT); aKr=perturb(k4,K_REP)
_=mc_vmap(aA[:2],aG[:2],aKa[:2],aKr[:2],jnp.float32(C_MIR210),jnp.float32(C_MIR486))  # warmup
Pc_mc=np.array(mc_vmap(aA,aG,aKa,aKr,jnp.float32(C_MIR210),jnp.float32(C_MIR486)))
Ph_mc=np.array(mc_vmap(aA,aG,aKa,aKr,jnp.float32(H_MIR210),jnp.float32(H_MIR486)))
t_mc=time.time()-t0
robust=((Pc_mc>=LETHAL_NM)&(Ph_mc<LETHAL_NM))
print(f"Monte Carlo: {t_mc:.2f}s (JAX GPU)  Robustness={robust.mean()*100:.1f}%  FP={( Ph_mc>=LETHAL_NM).sum()}")

# Reference ODE (scipy for high-res plot)
def ode_ref(mir210,mir486):
    def ode(t,s):
        ha=mir210**HILL_N/(K_ACT**HILL_N+mir210**HILL_N)
        hr=K_REP**HILL_N/(K_REP**HILL_N+mir486**HILL_N)
        return [ALPHA_MAX*ha*hr-GAMMA*s[0]]
    t_ev=np.linspace(0,T_END,T_POINTS)
    sol=solve_ivp(ode,[0,T_END],[0.0],t_eval=t_ev,method='RK45',rtol=1e-8,atol=1e-10)
    return sol.t,sol.y[0]
tc,Pc=ode_ref(C_MIR210,C_MIR486); th,Ph=ode_ref(H_MIR210,H_MIR486)
print(f"Cancer peak: {Pc.max():.1f} nM  Healthy peak: {Ph.max():.1f} nM")

fig,axes=plt.subplots(1,2,figsize=(13,5))
axes[0].plot(tc,Pc,color='crimson',lw=2.5,label='Cancer')
axes[0].plot(th,Ph,color='steelblue',lw=2.5,label='Healthy')
axes[0].axhline(LETHAL_NM,color='black',linestyle='--',lw=1.5)
axes[0].set_title('Deterministic ODE'); axes[0].set_xlabel('Time (h)'); axes[0].legend(); axes[0].grid(alpha=0.3)
axes[1].hist(Pc_mc,bins=35,alpha=0.6,color='crimson',label='Cancer',edgecolor='black')
axes[1].hist(Ph_mc,bins=35,alpha=0.6,color='steelblue',label='Healthy',edgecolor='black')
axes[1].axvline(LETHAL_NM,color='black',linestyle='--',lw=2)
axes[1].set_title(f'Monte Carlo (JAX GPU)  Robust={robust.mean()*100:.1f}%')
axes[1].set_xlabel('Peak Caspase-9 (nM)'); axes[1].legend()
plt.tight_layout(); plt.savefig(RESULTS_DIR/'p2a_ode_mc.png',dpi=120); plt.show(); plt.close()
