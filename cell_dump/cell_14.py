# CELL 14 [code] - 6677 chars
# ══════════════════════════════════════════════════════════════════════
# Phase 3D — Head-to-Head Circuit Comparison
# AI circuit: (EHF OR TMC5) AND NOT SRGN
# Literature circuit: (SCGB3A2 OR TOX3) AND NOT IGLC2
# ══════════════════════════════════════════════════════════════════════
import numpy as np, pandas as pd, matplotlib.pyplot as plt
import torch

print("Phase 3D — Head-to-Head Comparative Evaluation")
print("="*60)

# ── Guard ──────────────────────────────────────────────────────────────
_p3b_ok2 = all(v in globals() for v in ['over_H','over_H_names','under_H','under_H_names',
                                          'labels_arr','n_cancer','n_other'])
if not _p3b_ok2:
    raise SystemExit("Run Phase 3B first — Hill tensors needed.")

def get_hill_arr(gene):
    if gene in over_H_names:
        return over_H[:, over_H_names.index(gene)].cpu().numpy()
    if gene in under_H_names:
        return under_H[:, under_H_names.index(gene)].cpu().numpy()
    if gene in pool_g2i:
        return expr_gpu[:, pool_g2i[gene]].float().cpu().numpy()
    print(f"  ⚠ {gene} not in Hill tensors — using zero (dropout artifact)")
    return np.zeros(labels_arr.shape[0], dtype=np.float32)

def eval_soft_gate(p1, p2, rep, label):
    h1  = get_hill_arr(p1)
    h2  = get_hill_arr(p2)
    hr  = get_hill_arr(rep)
    gate_out = (1 - (1 - h1) * (1 - h2)) * (1 - hr)
    P_ss = gate_out * (ALPHA_MAX / GAMMA)
    is_cancer = labels_arr.astype(bool)
    fired = P_ss >= LETHAL_NM
    tp = (is_cancer & fired).sum()
    fp = (~is_cancer & fired).sum()
    kill_rate = tp / n_cancer * 100
    fp_rate   = fp / n_other  * 100
    print(f"  {label}:")
    print(f"    Kill rate: {kill_rate:.2f}%  ({tp:,} / {n_cancer:,})")
    print(f"    FP rate:   {fp_rate:.4f}%  ({fp:,} / {n_other:,})")
    return dict(label=label, p1=p1, p2=p2, rep=rep,
                tp=int(tp), fp=int(fp), kill_pct=round(kill_rate,2),
                fp_pct=round(fp_rate,4), P_ss=P_ss)

print("\nEvaluating both circuits on 117,266 TME cells...")

res_AI  = eval_soft_gate("EHF",    "TMC5", "SRGN",  "Circuit A — AI global optimum")
res_LIT = eval_soft_gate("SCGB3A2","TOX3", "IGLC2", "Circuit B — Literature-derived")

# ── Summary table ──────────────────────────────────────────────────────
print("\n" + "="*60)
print("HEAD-TO-HEAD: AI CIRCUIT vs LITERATURE CIRCUIT")
print("="*60)
print(f"  {'Metric':<35s} {'AI (EHF/TMC5/SRGN)':>22s} {'Literature (SCGB3A2/TOX3/IGLC2)':>32s}")
print(f"  {'-'*35} {'-'*22} {'-'*32}")
for k, (va, vl) in [
    ("Kill rate",  (f"{res_AI['kill_pct']}%", f"{res_LIT['kill_pct']}%")),
    ("FP rate",    (f"{res_AI['fp_pct']}%",   f"{res_LIT['fp_pct']}%")),
    ("TP (killed)",   (f"{res_AI['tp']:,}",    f"{res_LIT['tp']:,}")),
    ("FP (harmed)",   (f"{res_AI['fp']:,}",    f"{res_LIT['fp']:,}")),
    ("Cancer missed", (f"{n_cancer-res_AI['tp']:,}", f"{n_cancer-res_LIT['tp']:,}")),
    ("Immune saved",  (f"{n_other-res_AI['fp']:,}", f"{n_other-res_LIT['fp']:,}")),
]:
    print(f"  {k:<35s} {va:>22s} {vl:>32s}")

delta_kill = res_AI['kill_pct'] - res_LIT['kill_pct']
delta_fp   = res_LIT['fp_pct']  - res_AI['fp_pct']
print(f"\n  AI advantage: +{delta_kill:.1f}% efficacy  +{delta_fp:.2f}% safety margin")
rescued   = res_AI['tp']  - res_LIT['tp']
protected = res_LIT['fp'] - res_AI['fp']
print(f"  AI rescued {rescued:,} more cancer cells | protected {protected:,} more immune cells")

# ── Visualisation ─────────────────────────────────────────────────────
fig, axes = plt.subplots(1, 3, figsize=(18, 5))

# (a) Kill vs FP scatter
ax = axes[0]
ax.scatter([res_AI['fp_pct']], [res_AI['kill_pct']], s=200, color='#dc2626',
            zorder=5, label=f"AI: EHF/TMC5/SRGN\n({res_AI['kill_pct']}% kill, {res_AI['fp_pct']}% FP)")
ax.scatter([res_LIT['fp_pct']], [res_LIT['kill_pct']], s=200, color='#6366f1', marker='s',
            zorder=5, label=f"Lit: SCGB3A2/TOX3/IGLC2\n({res_LIT['kill_pct']}% kill, {res_LIT['fp_pct']}% FP)")
ax.axhline(88, color='#dc2626', ls=':', lw=1, alpha=0.5)
ax.axhline(res_LIT['kill_pct'], color='#6366f1', ls=':', lw=1, alpha=0.5)
ax.set_xlabel("False Positive Rate (%)"); ax.set_ylabel("Cancer Kill Rate (%)")
ax.set_title("Therapeutic Window\nAI vs Literature Circuit")
ax.legend(fontsize=8); ax.grid(alpha=0.25)

# (b) Caspase-9 distribution both circuits
ax2 = axes[1]
is_c = labels_arr.astype(bool)
bins = np.linspace(0, 700, 80)
ax2.hist(res_AI['P_ss'][is_c],  bins=bins, density=True, alpha=0.6, color='#dc2626',  label='Cancer — AI')
ax2.hist(res_AI['P_ss'][~is_c], bins=bins, density=True, alpha=0.4, color='#93c5fd',  label='Healthy — AI')
ax2.hist(res_LIT['P_ss'][is_c], bins=bins, density=True, alpha=0.4, color='#7c3aed',
          label='Cancer — Lit', linestyle='--', histtype='step', linewidth=2)
ax2.axvline(LETHAL_NM, color='black', ls='--', lw=2, label='Threshold 150 nM')
ax2.set_xlabel("Predicted Caspase-9 (nM)"); ax2.set_ylabel("Density")
ax2.set_title("Caspase-9 Distribution\nBoth Circuits")
ax2.legend(fontsize=7); ax2.grid(alpha=0.25)

# (c) Bar chart: outcomes
ax3 = axes[2]
categories = ['Cancer killed','Cancer missed','Immune killed','Immune spared']
ai_vals  = [res_AI['tp'],  n_cancer-res_AI['tp'],  res_AI['fp'],  n_other-res_AI['fp']]
lit_vals = [res_LIT['tp'], n_cancer-res_LIT['tp'], res_LIT['fp'], n_other-res_LIT['fp']]
x = np.arange(len(categories)); w = 0.35
bars1 = ax3.bar(x-w/2, ai_vals,  w, color=['#dc2626','#fca5a5','#fca5a5','#059669'], label='AI circuit')
bars2 = ax3.bar(x+w/2, lit_vals, w, color=['#7c3aed','#c4b5fd','#c4b5fd','#34d399'], label='Literature')
ax3.set_xticks(x); ax3.set_xticklabels(categories, fontsize=9, rotation=15)
ax3.set_ylabel("Cell count")
ax3.set_title(f"Outcome Comparison\n+{rescued:,} cancer rescued | +{protected:,} immune protected")
ax3.legend(); ax3.grid(alpha=0.25, axis='y')
for bar in bars1: ax3.text(bar.get_x()+bar.get_width()/2, bar.get_height()+50, f'{int(bar.get_height()):,}', ha='center', fontsize=7)

plt.suptitle("Phase 3D — AI Circuit vs Literature Circuit: Head-to-Head Evaluation\n"
             f"AI: +{delta_kill:.1f}% kill rate | +{delta_fp:.2f}% safety margin\n"
             f"+{rescued:,} cancer cells rescued | +{protected:,} immune cells protected",
             fontsize=11)
plt.tight_layout()
plt.savefig(RESULTS_DIR/'p3d_head_to_head.png', dpi=150, bbox_inches='tight')
plt.show(); plt.close()
print("\nHead-to-head comparison plot saved → p3d_head_to_head.png")

# Save comparison CSV
pd.DataFrame([
    {**{k:v for k,v in res_AI.items()  if k!='P_ss'}},
    {**{k:v for k,v in res_LIT.items() if k!='P_ss'}},
]).to_csv(RESULTS_DIR/'p3d_comparison.csv', index=False)
print("Comparison data saved → p3d_comparison.csv")
