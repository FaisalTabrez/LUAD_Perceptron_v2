# CELL 09 [code] - 5645 chars
# ══════════════════════════════════════════════════════════════════════
# Phase 2C — Spatial Transduction Heterogeneity (AAV6.2FF Poisson MOI)
# Models non-uniform viral delivery across solid tumor microenvironment.
# Addresses Recommendation 2: Poisson MOI distribution predicts spatial
# efficacy, minimum therapeutic titer, and in vivo diffusion limits.
# ══════════════════════════════════════════════════════════════════════
import numpy as np, matplotlib.pyplot as plt, pandas as pd
import time

print('Phase 2C — Spatial Transduction Heterogeneity')
print('='*55)
print('Modeling AAV6.2FF Poisson MOI delivery across tumor\n')

# ── Parameters ────────────────────────────────────────────────────────
N_CELLS_SIM   = 10_000       # Cells per spatial bin
N_SPATIAL     = 20           # Spatial bins (vasculature -> core)
MEAN_MOI_LIST = [1, 2, 5, 10, 25, 50, 100, 500]  # Clinical titer sweep
K_MOI         = 5.0          # Episome expression half-saturation
DIFF_DECAY    = 0.15         # Exponential decay per spatial bin
P_MAX_V       = ALPHA_MAX / GAMMA   # Max SS protein (nM)

# Cancer-cell Hill gate reference from Phase 2
h_act_c = C_MIR210**HILL_N / (K_ACT**HILL_N + C_MIR210**HILL_N)
h_rep_c = K_REP**HILL_N / (K_REP**HILL_N + C_MIR486**HILL_N)
GATE_C  = h_act_c * h_rep_c  # Fractional gate activation

np.random.seed(SEED)
t0 = time.time()

# ── Poisson MOI x Spatial Diffusion Model ─────────────────────────────
# lambda(x) = lambda_mean * exp(-decay * x)
# Near vasculature (x=0): full titer. Deep tumor interior: attenuated.
results_sp = []
kill_matrix = np.zeros((len(MEAN_MOI_LIST), N_SPATIAL))

for mi, mean_moi in enumerate(MEAN_MOI_LIST):
    for si in range(N_SPATIAL):
        local_lam = mean_moi * np.exp(-DIFF_DECAY * si)
        cell_mois = np.random.poisson(local_lam, size=N_CELLS_SIM)
        # Per-cell effective production: saturating episome copy number
        eff_alpha = GATE_C * (cell_mois / (cell_mois + K_MOI))
        casp_ss   = eff_alpha * P_MAX_V
        kill_rate = (casp_ss >= LETHAL_NM).mean()
        kill_matrix[mi, si] = kill_rate
        results_sp.append({
            'mean_moi': mean_moi, 'spatial_bin': si,
            'local_lambda': round(local_lam, 2),
            'mean_cell_moi': round(cell_mois.mean(), 2),
            'kill_rate_pct': round(kill_rate * 100, 2),
            'mean_caspase_nM': round(casp_ss.mean(), 1),
            'pct_zero_MOI': round((cell_mois == 0).mean() * 100, 1)
        })

res_sp_df = pd.DataFrame(results_sp)

# ── Minimum Therapeutic Titer ─────────────────────────────────────────
overall_kills = []
for mean_moi in MEAN_MOI_LIST:
    sub = res_sp_df[res_sp_df.mean_moi == mean_moi]
    ok = sub.kill_rate_pct.mean()
    overall_kills.append({'mean_moi': mean_moi, 'overall_kill_pct': round(ok, 2)})

kill_sum = pd.DataFrame(overall_kills)
ther = kill_sum[kill_sum.overall_kill_pct >= 80]
min_ther = int(ther.mean_moi.min()) if len(ther) > 0 else None

print(f'Simulation: {len(MEAN_MOI_LIST)} MOIs x {N_SPATIAL} bins x {N_CELLS_SIM:,} cells')
print(f'Completed in {time.time()-t0:.1f}s\n')
print('Overall Kill Rate by Mean MOI:')
print(kill_sum.to_string(index=False))
if min_ther:
    print(f'\nMinimum therapeutic MOI (>=80% spatially-averaged kill): {min_ther}')
else:
    print('\nNo MOI achieved >=80% kill across all spatial bins')
print(f'Diffusion limit: MOI={MEAN_MOI_LIST[-1]}, deepest bin kill={kill_matrix[-1,-1]*100:.1f}%')

# ── Publication Plots ──────────────────────────────────────────────────
fig, axes = plt.subplots(1, 3, figsize=(18, 5.5))

# (a) Heatmap: Kill rate vs Distance x Mean MOI
ax = axes[0]
im = ax.imshow(kill_matrix * 100, aspect='auto', cmap='RdYlGn',
               origin='lower', vmin=0, vmax=100,
               extent=[0, N_SPATIAL, -0.5, len(MEAN_MOI_LIST)-0.5])
ax.set_yticks(range(len(MEAN_MOI_LIST)))
ax.set_yticklabels(MEAN_MOI_LIST)
ax.set_xlabel('Distance from Vasculature (bin)')
ax.set_ylabel('Mean MOI (viral titer)')
ax.set_title('Spatial Kill Rate (%)\nAAV6.2FF Poisson Transduction')
plt.colorbar(im, ax=ax, label='Kill Rate (%)')

# (b) Kill-distance curves at selected MOIs
ax = axes[1]
for mi, moi in enumerate(MEAN_MOI_LIST):
    if moi in [1, 5, 10, 50, 100, 500]:
        ax.plot(range(N_SPATIAL), kill_matrix[mi]*100, 'o-',
                label=f'MOI={moi}', lw=2, ms=4)
ax.axhline(80, color='black', ls='--', lw=1.5, label='80% therapeutic')
ax.set_xlabel('Distance from Vasculature (bin)')
ax.set_ylabel('Kill Rate (%)'); ax.set_ylim(-5, 105)
ax.set_title('Kill Gradient\n(Poisson MOI x Diffusion)')
ax.legend(fontsize=8); ax.grid(alpha=0.3)

# (c) Caspase-9 distributions at MOI=5 vs MOI=50 (perivascular)
ax = axes[2]
for moi_v, clr in [(5,'steelblue'),(50,'crimson')]:
    cm = np.random.poisson(moi_v, N_CELLS_SIM)
    ea = GATE_C * (cm / (cm + K_MOI))
    cs = ea * P_MAX_V
    ax.hist(cs, bins=60, density=True, alpha=0.6, color=clr,
            edgecolor='black', lw=0.3, label=f'MOI={moi_v}')
ax.axvline(LETHAL_NM, color='black', ls='--', lw=2, label=f'Lethal ({LETHAL_NM} nM)')
ax.set_xlabel('Predicted SS Caspase-9 (nM)'); ax.set_ylabel('Density')
ax.set_title('Caspase-9 Distribution\n(Perivascular Cancer Cells)')
ax.legend(fontsize=8); ax.grid(alpha=0.3)

plt.suptitle('Spatial Transduction Heterogeneity — AAV6.2FF Poisson MOI',
             fontsize=12, fontweight='bold')
plt.tight_layout()
plt.savefig(RESULTS_DIR/'p2c_spatial_moi.png', dpi=150, bbox_inches='tight')
plt.show(); plt.close()

print(f'\nSaved -> p2c_spatial_moi.png')
res_sp_df.to_csv(RESULTS_DIR/'p2c_spatial_moi.csv', index=False)
kill_sum.to_csv(RESULTS_DIR/'p2c_moi_kill_summary.csv', index=False)