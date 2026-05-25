# CELL 12 [code] - 4104 chars
import csv
import time

REWARD_TP=1.0; PENALTY_FP=5.0; REP_CHUNK=5

print(f"Boolean search using pre-computed DE pools")
print(f"  Promoter pool: {len(over_names)}  Repressor pool: {len(under_names)}")
print(f"  Combinations: {len(over_names)**2*len(under_names):,}")

oi=[pool_g2i[g] for g in over_names if g in pool_g2i]
ui=[pool_g2i[g] for g in under_names if g in pool_g2i]

over_names =[pool_gene_names[i] for i in oi]
under_names=[pool_gene_names[i] for i in ui]

over_mat = expr_gpu[:,oi].float()
under_mat= expr_gpu[:,ui].float()

pct_o=torch.quantile(over_mat, BOOL_PCT/100,dim=0)
pct_u=torch.quantile(under_mat,BOOL_PCT/100,dim=0)

bool_over =(over_mat > pct_o).to(torch.float16).contiguous()
bool_under=(under_mat<=pct_u).to(torch.float16).contiguous()

labels_row=labels_gpu.unsqueeze(0).to(torch.float16)
n_cells=bool_over.shape[0]

if GPU:
    print(f"VRAM after binarise: {torch.cuda.memory_allocated()/1e9:.2f} GB")

print(f"\nGPU Boolean exhaustive search...")

# =========================================================
# 🔷 STREAM TO CSV (NO RAM BUILDUP)
# =========================================================
csv_path = RESULTS_DIR/'p3a_boolean_gates.csv'

with open(csv_path, 'w', newline='') as f:
    writer = csv.writer(f)
    writer.writerow([
        'promoter1','promoter2','repressor',
        'tp','tn','fp','fn',
        'sensitivity','fp_rate','reward'
    ])

t0=time.time()
buffer = []

for p1i,p1 in enumerate(over_names):
    b_p1 = bool_over[:,p1i:p1i+1]
    b_or = torch.clamp(b_p1 + bool_over, max=1)

    for rs in range(0,len(under_names),REP_CHUNK):
        re=min(rs+REP_CHUNK,len(under_names))
        b_rep=bool_under[:,rs:re]

        tp_mat = torch.zeros((len(over_names), re-rs), device=expr_gpu.device)
        fp_mat = torch.zeros_like(tp_mat)

        for ri in range(re-rs):
            b_r = b_rep[:,ri:ri+1]

            gate2d = b_or * b_r
            fires = gate2d.sum(0)
            tp    = (labels_row @ gate2d).squeeze(0)

            tp_mat[:,ri] = tp
            fp_mat[:,ri] = fires - tp

        tp_cpu=tp_mat.cpu().numpy().astype(int)
        fp_cpu=fp_mat.cpu().numpy().astype(int)
        rew_cpu=(REWARD_TP*tp_mat-PENALTY_FP*fp_mat).cpu().numpy()

        del tp_mat, fp_mat
        torch.cuda.empty_cache()

        for p2i in range(len(over_names)):
            if over_names[p2i]<=p1: continue
            for ri,rep in enumerate(under_names[rs:re]):
                tp = tp_cpu[p2i,ri]
                fp = fp_cpu[p2i,ri]

                buffer.append([
                    p1,
                    over_names[p2i],
                    rep,
                    int(tp),
                    int(n_other-fp),
                    int(fp),
                    int(n_cancer-tp),
                    round(tp/n_cancer*100,2) if n_cancer>0 else 0,
                    round(fp/n_other*100,4) if n_other>0 else 0,
                    round(float(rew_cpu[p2i,ri]),2)
                ])

        # ✅ Flush buffer periodically (prevents RAM growth)
        if len(buffer) >= 5000:
            with open(csv_path, 'a', newline='') as f:
                writer = csv.writer(f)
                writer.writerows(buffer)
            buffer.clear()

    if (p1i+1)%50==0:
        print(f"  p1 {p1i+1}/{len(over_names)} | {time.time()-t0:.0f}s")

# Flush remaining buffer
if buffer:
    with open(csv_path, 'a', newline='') as f:
        writer = csv.writer(f)
        writer.writerows(buffer)
    buffer.clear()

print(f"\nSearch complete in {time.time()-t0:.1f}s")

# =========================================================
# 🔷 LOAD RESULTS (SAFE)
# =========================================================
bool_df=pd.read_csv(csv_path)
bool_df=bool_df.sort_values('reward',ascending=False).reset_index(drop=True)

best=bool_df.iloc[0]

print(f"OPTIMUM: ({best.promoter1} OR {best.promoter2}) AND NOT {best.repressor}")
print(f"  Kill={best.sensitivity:.2f}%  FP={best.fp_rate:.4f}%  TP={best.tp}/{n_cancer}  FP={best.fp}/{n_other}")

print(bool_df.head(5)[['promoter1','promoter2','repressor','sensitivity','fp_rate','reward']].to_string())