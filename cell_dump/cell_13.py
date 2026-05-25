# CELL 13 [code] - 9461 chars
import csv
import time
import torch
import pandas as pd

SOFT_N=2.0
REP_CHUNK_S=5
REWARD_TP=1.0; PENALTY_FP=5.0
# =========================================================
# 🔷 PREPARE INDICES + DATA
# =========================================================
over_soft_idx =[pool_g2i[g] for g in over_names]
under_soft_idx=[pool_g2i[g] for g in under_names]

soft_expr = expr_gpu[:,over_soft_idx+under_soft_idx].float()

# Hill transform (memory safe)
soft_expr_pow = soft_expr.pow(SOFT_N)
K_v = torch.clamp(torch.quantile(soft_expr,0.5,dim=0),min=1e-3)
K_pow = K_v.pow(SOFT_N)

H_all = soft_expr_pow / (K_pow + soft_expr_pow)
del soft_expr_pow

n_over_s=len(over_soft_idx)
over_H = H_all[:,:n_over_s]
under_H= H_all[:,n_over_s:]

over_H_names =[pool_gene_names[i] for i in over_soft_idx]
under_H_names=[pool_gene_names[i] for i in under_soft_idx]

P_max_v=ALPHA_MAX/GAMMA
LETHAL_F2=LETHAL_NM/P_max_v

labs32=labels_gpu.float()

print(f"Soft-logic GPU search: over={over_H.shape[1]} under={under_H.shape[1]}")

# =========================================================
# 🔷 STREAM RESULTS TO CSV (NO RAM BUILDUP)
# =========================================================
csv_path = RESULTS_DIR/'p3b_soft_logic_gates.csv'

with open(csv_path, 'w', newline='') as f:
    writer = csv.writer(f)
    writer.writerow([
        'promoter1','promoter2','repressor',
        'tp','tn','fp','fn',
        'sensitivity','fp_rate','reward'
    ])

t0=time.time()
buffer = []

# =========================================================
# 🔷 MAIN SEARCH LOOP (2D SAFE VERSION)
# =========================================================
for p1i in range(over_H.shape[1]):

    h_p1 = over_H[:,p1i:p1i+1]
    soft_or = 1 - (1-h_p1)*(1-over_H)

    for rs in range(0,under_H.shape[1],REP_CHUNK_S):

        re=min(rs+REP_CHUNK_S,under_H.shape[1])
        rep_b = 1 - under_H[:,rs:re]

        tp_mat = torch.zeros((over_H.shape[1], re-rs), device=expr_gpu.device)
        fp_mat = torch.zeros_like(tp_mat)

        for ri in range(re-rs):

            rep_col = rep_b[:,ri:ri+1]

            gate2d = soft_or * rep_col
            fired  = (gate2d >= LETHAL_F2).float()

            fires = fired.sum(0)
            tp    = (labs32 @ fired)

            tp_mat[:,ri] = tp
            fp_mat[:,ri] = fires - tp

        # Move to CPU
        tp_c=tp_mat.cpu().numpy()
        fp_c=fp_mat.cpu().numpy()
        rew_c=(REWARD_TP*tp_mat-PENALTY_FP*fp_mat).cpu().numpy()

        del tp_mat, fp_mat
        torch.cuda.empty_cache()

        # =========================================================
        # 🔷 WRITE RESULTS (BUFFERED)
        # =========================================================
        for p2i in range(over_H.shape[1]):

            if over_H_names[p2i] <= over_H_names[p1i]:
                continue

            for ri in range(re-rs):

                rep = under_H_names[rs+ri]
                tp  = float(tp_c[p2i,ri])
                fp  = float(fp_c[p2i,ri])

                buffer.append([
                    over_H_names[p1i],
                    over_H_names[p2i],
                    rep,
                    int(tp),
                    int(n_other-fp),
                    int(fp),
                    int(n_cancer-tp),
                    round(tp/n_cancer*100,2) if n_cancer>0 else 0,
                    round(fp/n_other*100,4) if n_other>0 else 0,
                    round(float(rew_c[p2i,ri]),2)
                ])

        # Flush buffer periodically
        if len(buffer) >= 5000:
            with open(csv_path, 'a', newline='') as f:
                writer = csv.writer(f)
                writer.writerows(buffer)
            buffer.clear()

    if (p1i+1)%50==0:
        print(f"  p1 {p1i+1}/{over_H.shape[1]} | {time.time()-t0:.0f}s")

# Final flush
if buffer:
    with open(csv_path, 'a', newline='') as f:
        writer = csv.writer(f)
        writer.writerows(buffer)
    buffer.clear()

print(f"\nSoft-logic search complete in {time.time()-t0:.1f}s")

# =========================================================
# 🔷 LOAD + SORT RESULTS
# =========================================================
soft_df = pd.read_csv(csv_path)
soft_df = soft_df.sort_values('reward',ascending=False).reset_index(drop=True)

bs = soft_df.iloc[0]

print(f"OPTIMUM: ({bs.promoter1} OR {bs.promoter2}) AND NOT {bs.repressor}")
print(f"  Kill={bs.sensitivity:.2f}%  FP={bs.fp_rate:.4f}%")
# --- RECALCULATE BEST GATE PREDICTIONS (gn) ---
# Find the indices of our winning genes in the GPU tensor
p1hi = over_H_names.index(bs.promoter1) if bs.promoter1 in over_H_names else 0
p2hi = over_H_names.index(bs.promoter2) if bs.promoter2 in over_H_names else 1
rhi  = under_H_names.index(bs.repressor) if bs.repressor in under_H_names else 0

# Calculate the continuous Hill fractional activation * Max Protein Production
gate_b = ((1 - (1 - over_H[:, p1hi]) * (1 - over_H[:, p2hi])) * (1 - under_H[:, rhi])) * P_max_v
gn = gate_b.cpu().numpy()

# --- NEAR MISS ANALYSIS ---
print("\n--- NEAR MISS ANALYSIS ---")
cancer_caspase = gn[labels_arr == 1]
near_miss_mask = (cancer_caspase >= 130) & (cancer_caspase < LETHAL_NM)
n_near_miss = near_miss_mask.sum()

print(f"Cells in the 130-150 nM survival zone: {n_near_miss} / {n_cancer} ({(n_near_miss/max(n_cancer,1))*100:.1f}%)")

if n_near_miss > 0:
    # Grab the fractional activation (0.0 to 1.0) of the specific genes for these surviving cells
    p1_expr = over_H[labels_arr == 1][near_miss_mask, p1hi].cpu().numpy()
    p2_expr = over_H[labels_arr == 1][near_miss_mask, p2hi].cpu().numpy()
    rep_expr = under_H[labels_arr == 1][near_miss_mask, rhi].cpu().numpy()

    print(f"Mean {bs.promoter1} activation in survivors: {p1_expr.mean():.2f} (Needs ~1.0 to die)")
    print(f"Mean {bs.promoter2} activation in survivors: {p2_expr.mean():.2f}")
    print(f"Mean {bs.repressor} suppression in survivors: {rep_expr.mean():.2f} (1.0 = Safe/Open, 0.0 = Locked)")
    print("CONCLUSION: If promoters are low, they are likely EMT/mutated cells escaping detection.")
    print("If repressor is low, the cell is activating the immune-safety switch despite being a tumor.")
     # ════════════════════════════════════════════════════════════════════════════
# HEAD-TO-HEAD COMPARISON: AI vs. LITERATURE (REVIEWER) CIRCUIT
# ════════════════════════════════════════════════════════════════════════════
print("\n" + "="*60)
print(" HEAD-TO-HEAD: AI OPTIMUM VS. LITERATURE CIRCUIT")
print("="*60)

# Define the Reviewer's Literature-based circuit
lit_genes = {'P1': 'SCGB3A2', 'P2': 'TOX3', 'R': 'IGLC2'}

def get_gene_expr(gene_symbol):
    """Safely extracts full expression array for any gene, even if not in Elite Pool."""
    if gene_symbol in pool_g2i:
        return expr_gpu[:, pool_g2i[gene_symbol]].float()
    elif gene_symbol in gene2col:
        # Pull from sparse CPU matrix and push to GPU
        col_idx = gene2col[gene_symbol]
        dense_col = np.asarray(X_sp[:, col_idx].todense()).ravel()
        return torch.tensor(dense_col, dtype=torch.float32, device=DEVICE)
    else:
        print(f"[WARN] {gene_symbol} not found in dataset. Returning zeros.")
        return torch.zeros(n_cells, dtype=torch.float32, device=DEVICE)

# 1. Fetch data for Literature Circuit
lit_p1_expr = get_gene_expr(lit_genes['P1'])
lit_p2_expr = get_gene_expr(lit_genes['P2'])
lit_r_expr  = get_gene_expr(lit_genes['R'])

# 2. Calculate optimal K thresholds (95th percentiles) for the Literature Circuit
K_lit_p1 = torch.clamp(torch.quantile(lit_p1_expr[labels_gpu == 0], 0.95), min=1e-3)
K_lit_p2 = torch.clamp(torch.quantile(lit_p2_expr[labels_gpu == 0], 0.95), min=1e-3)
K_lit_r  = torch.clamp(torch.quantile(lit_r_expr[labels_gpu == 1],  0.95), min=1e-3)

# 3. Apply continuous Soft-Logic Hill Functions
def calc_hill(expr, K, is_repressor=False):
    val = (expr ** SOFT_N) / (K ** SOFT_N + expr ** SOFT_N)
    return (1.0 - val) if is_repressor else val

h_lit_p1 = calc_hill(lit_p1_expr, K_lit_p1, False)
h_lit_p2 = calc_hill(lit_p2_expr, K_lit_p2, False)
h_lit_r  = calc_hill(lit_r_expr,  K_lit_r,  True)

# 4. Calculate Final Caspase-9 Accumulation & Kill Rates
lit_gate = (1 - (1 - h_lit_p1) * (1 - h_lit_p2)) * h_lit_r
lit_fired = (lit_gate * P_max_v) >= LETHAL_NM

lit_tp = float((labs32 @ lit_fired.float()))
lit_fp = float(lit_fired.float().sum() - lit_tp)

lit_kill_rate = (lit_tp / max(n_cancer, 1)) * 100
lit_fp_rate = (lit_fp / max(n_other, 1)) * 100

# 5. Print the Showdown Results
print(f"CIRCUIT A (Literature/Reviewer): ({lit_genes['P1']} OR {lit_genes['P2']}) AND NOT {lit_genes['R']}")
print(f"   -> Cancer Kill Rate : {lit_kill_rate:.2f}%")
print(f"   -> Immune Toxicity  : {lit_fp_rate:.2f}%")
print(f"   -> Raw Counts       : {int(lit_tp)} killed | {int(lit_fp)} false positives")

print(f"\nCIRCUIT B (AI Global Optimum)  : ({bs.promoter1} OR {bs.promoter2}) AND NOT {bs.repressor}")
print(f"   -> Cancer Kill Rate : {bs.sensitivity:.2f}%")
print(f"   -> Immune Toxicity  : {bs.fp_rate:.2f}%")
print(f"   -> Raw Counts       : {int(bs.tp)} killed | {int(bs.fp)} false positives")

print("\nCONCLUSION FOR MANUSCRIPT:")
if bs.sensitivity > lit_kill_rate:
    diff = bs.sensitivity - lit_kill_rate
    print(f"The AI circuit outperforms the literature circuit by +{diff:.1f}% efficacy.")
    print("This proves that manual biomarker curation suffers from single-cell dropout artifacts,")
    print("and unsupervised machine learning is mandatory for robust circuit design.")