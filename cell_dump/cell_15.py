# CELL 15 [code] - 8223 chars

# ── Phase 3B variable guard ───────────────────────────────────────────────
# Checks that soft-logic outputs (over_H, over_H_names, etc.) exist.
# These are defined in Phase 3B (soft-logic cell). If missing, the cell
# prints instructions and exits gracefully.
_p3b_ok = all(v in globals() for v in ['over_H','over_H_names','under_H','under_H_names',
                                         'labels_arr','n_cancer','n_other','adata'])
if not _p3b_ok:
    missing = [v for v in ['over_H','over_H_names','under_H','under_H_names',
                             'labels_arr','n_cancer','n_other','adata']
               if v not in globals()]
    print(f"⚠ Phase 3B variables not in scope: {missing}")
    print("Please run the Phase 3B (soft-logic gate search) cell first, then re-run this cell.")
    raise SystemExit("Phase 3B prerequisite not met — run Phase 3B first.")
print("✓ Phase 3B variables confirmed.")
# ─────────────────────────────────────────────────────────────────────────────
# ══════════════════════════════════════════════════════════════════════
# Recommendation 5 — False-Positive Cell Characterisation
# Identifies which healthy/immune cells the gate fires in,
# quantifies IGLC2 (repressor) expression deficit in FP cells,
# and characterises near-miss cancer cells (130–150 nM zone).
# ══════════════════════════════════════════════════════════════════════
import numpy as np, pandas as pd, matplotlib.pyplot as plt

print("Phase 3C — False-Positive Cell Characterisation")
print("="*55)

p1_gene  = bs.promoter1  if 'bs' in globals() else 'SCGB3A2'
p2_gene  = bs.promoter2  if 'bs' in globals() else 'TOX3'
rep_gene = bs.repressor  if 'bs' in globals() else 'IGLC2'
print(f"Gate: ({p1_gene} OR {p2_gene}) AND NOT {rep_gene}")

def get_hill_arr(gene):
    """Retrieve Hill-function output array for a gene."""
    if gene in over_H_names:
        return over_H[:, over_H_names.index(gene)].cpu().numpy()
    if gene in under_H_names:
        return under_H[:, under_H_names.index(gene)].cpu().numpy()
    if gene in pool_g2i:
        return expr_gpu[:, pool_g2i[gene]].float().cpu().numpy()
    return np.zeros(labels_arr.shape[0], dtype=np.float32)

h_p1  = get_hill_arr(p1_gene)
h_p2  = get_hill_arr(p2_gene)
h_rep = get_hill_arr(rep_gene)

# Gate output → Caspase-9 nM (soft-logic)
gate_out = (1 - (1 - h_p1) * (1 - h_p2)) * (1 - h_rep)
P_ss_all = gate_out * (ALPHA_MAX / GAMMA)

is_cancer = labels_arr.astype(bool)
is_other  = ~is_cancer
fired     = P_ss_all >= LETHAL_NM

fp_mask        = is_other  & fired
cancer_fire    = is_cancer & fired
near_miss_mask = is_cancer & (P_ss_all >= 130) & (P_ss_all < LETHAL_NM)

fp_idx        = np.where(fp_mask)[0]
near_miss_idx = np.where(near_miss_mask)[0]

print(f"\nGate firing summary:")
print(f"  Cancer killed  (≥{LETHAL_NM} nM): {cancer_fire.sum():,} / {n_cancer:,} "
      f"({cancer_fire.sum()/n_cancer*100:.2f}%)")
print(f"  Cancer near-miss (130–{LETHAL_NM} nM): {near_miss_mask.sum():,} "
      f"({near_miss_mask.sum()/n_cancer*100:.2f}%)")
print(f"  False positives (healthy ≥{LETHAL_NM}): {fp_mask.sum():,} / {n_other:,} "
      f"({fp_mask.sum()/n_other*100:.4f}%)")

# ── Cell-type breakdown ────────────────────────────────────────────────
fp_celltypes = pd.Series(dtype=str)
fp_labels_found = False
for col in ['author_cell_type_level_2','author_cell_type_level_1','cell_type','celltype']:
    if col in adata.obs.columns and len(fp_idx) > 0:
        fp_celltypes  = adata.obs[col].iloc[fp_idx].value_counts()
        nm_celltypes  = adata.obs[col].iloc[near_miss_idx].value_counts() if len(near_miss_idx) else pd.Series()
        print(f"\nFP cell types ({col}):\n{fp_celltypes.head(10).to_string()}")
        if len(nm_celltypes): print(f"\nNear-miss cancer cell types:\n{nm_celltypes.head(8).to_string()}")
        fp_labels_found = True
        break

# ── Repressor expression analysis ─────────────────────────────────────
print(f"\n{rep_gene} expression (raw) in cell groups:")
if rep_gene in pool_g2i:
    rep_expr = expr_gpu[:, pool_g2i[rep_gene]].float().cpu().numpy()
    groups = {
        f'FP healthy\n(n={fp_mask.sum()})':       rep_expr[fp_idx] if len(fp_idx) else np.array([0]),
        f'Spared healthy\n(n=2000)':               rep_expr[is_other & ~fp_mask][:2000],
        f'Cancer cells\n(n=2000)':                 rep_expr[is_cancer][:2000],
    }
    if len(near_miss_idx):
        groups[f'Near-miss\n(n={len(near_miss_idx)})'] = rep_expr[near_miss_idx]
    for grp, vals in groups.items():
        clean = grp.replace('\n',' ')
        print(f"  {clean:30s}: mean={vals.mean():.3f}  median={np.median(vals):.3f}")

    # Promoter expression in near-miss vs killed cancer
    if len(near_miss_idx):
        print(f"\nNear-miss vs killed cancer — promoter expression:")
        for gene, arr in [(p1_gene, h_p1),(p2_gene, h_p2),(rep_gene, h_rep)]:
            nm_m = arr[near_miss_idx].mean()
            kl_m = arr[cancer_fire].mean()
            print(f"  {gene:12s}: near-miss={nm_m:.3f}  killed={kl_m:.3f}  "
                  f"{'lower promoter' if gene!=rep_gene and nm_m<kl_m else 'higher repressor' if gene==rep_gene and nm_m>kl_m else 'similar'}")

# ── Plots ──────────────────────────────────────────────────────────────
fig, axes = plt.subplots(1, 3, figsize=(16, 4.5))

# (a) Caspase-9 distribution highlighting FP and near-miss
ax = axes[0]
bins = np.linspace(0, min(float(P_ss_all[is_cancer].max()), 800), 80)
ax.hist(P_ss_all[is_other & ~fp_mask], bins=bins, density=True, alpha=0.5,
        color='steelblue', label=f'Spared healthy ({int((is_other&~fp_mask).sum()):,})')
if fp_mask.sum():
    ax.hist(P_ss_all[fp_mask], bins=bins, density=True, alpha=0.8,
            color='orangered', label=f'FP cells ({fp_mask.sum():,})', hatch='//')
if near_miss_mask.sum():
    ax.hist(P_ss_all[near_miss_mask], bins=bins, density=True, alpha=0.5,
            color='gold', label=f'Near-miss cancer ({near_miss_mask.sum():,})')
ax.axvline(LETHAL_NM, color='black', ls='--', lw=2, label='Lethal threshold')
ax.set_xlabel('Predicted SS Caspase-9 (nM)'); ax.set_ylabel('Density')
ax.set_title('Gate Output Distribution'); ax.legend(fontsize=7); ax.grid(alpha=0.25)

# (b) Repressor boxplot
ax = axes[1]
if rep_gene in pool_g2i:
    data_bp  = [groups[k] for k in list(groups.keys())[:4]]
    labels_bp= [k.replace('\n',' ') for k in list(groups.keys())[:4]]
    ax.boxplot(data_bp, labels=labels_bp, patch_artist=True,
               boxprops=dict(facecolor='#ffe4b5'),
               medianprops=dict(color='red', lw=2))
    ax.set_title(f'{rep_gene} Expression\n(Safety repressor)')
    ax.set_ylabel('Normalised expression'); ax.grid(alpha=0.25)
    ax.tick_params(axis='x', labelsize=7)
else:
    ax.text(0.5,0.5,f'{rep_gene}\nnot in pool',ha='center',va='center',transform=ax.transAxes)

# (c) Cell-type pie chart
ax = axes[2]
if fp_labels_found and len(fp_celltypes) > 0:
    top_n  = 6
    sizes  = fp_celltypes.values[:top_n]
    lbls   = fp_celltypes.index[:top_n].tolist()
    if len(fp_celltypes) > top_n:
        sizes = np.append(sizes, fp_celltypes.values[top_n:].sum())
        lbls += [f'Other ({len(fp_celltypes)-top_n} types)']
    ax.pie(sizes, labels=lbls, autopct='%1.1f%%', startangle=90, textprops={'fontsize':8})
    ax.set_title(f'FP Cell Types\n(n={fp_mask.sum():,} total)')
else:
    ax.text(0.5,0.5,'No cell-type\nlabels available',ha='center',va='center',transform=ax.transAxes)
    ax.set_title('FP Cell Types')

plt.suptitle(f"False-Positive Analysis — ({p1_gene} OR {p2_gene}) AND NOT {rep_gene}",fontsize=11)
plt.tight_layout()
plt.savefig(RESULTS_DIR/'p3c_false_positive_analysis.png', dpi=150, bbox_inches='tight')
plt.show(); plt.close()
print("\nFP analysis saved → p3c_false_positive_analysis.png")

pd.DataFrame({'metric':['n_cancer','n_other','cancer_killed','kill_pct',
                         'false_positives','fp_pct','near_miss','near_miss_pct'],
    'value':[n_cancer,n_other,int(cancer_fire.sum()),
             round(cancer_fire.sum()/n_cancer*100,2),
             int(fp_mask.sum()),round(fp_mask.sum()/n_other*100,4),
             int(near_miss_mask.sum()),round(near_miss_mask.sum()/n_cancer*100,2)]
}).to_csv(RESULTS_DIR/'p3c_fp_summary.csv',index=False)
