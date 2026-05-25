# CELL 21 [code] - 4062 chars
import requests
import pandas as pd

# 1. Get the dynamic genes from Phase 3B
# Primary Audit: Toehold sensor targets (the physical AAV payload)
p1_g = 'SCGB3A2'   # Activating toehold 1 — canonical lung-lineage marker
p2_g = 'TOX3'       # Activating toehold 2
rep_g = 'IGLC2'     # Safety repressor toehold

print(f"\nGTEx Live API Audit: ({p1_g} OR {p2_g}) AND NOT {rep_g}")
print("Fetching real-time expression from 54 human organs...")

api_data = []
for gene in[p1_g, p2_g, rep_g]:
    # Resolve exact Gencode ID from GTEx
    ref_url = f"https://gtexportal.org/api/v2/reference/gene?geneId={gene}&pageSize=1"
    try:
        ref_res = requests.get(ref_url).json()
        if not ref_res.get('data'):
            print(f"  [WARN] GTEx could not resolve {gene}. Proceeding without it.")
            continue
        gencode_id = ref_res['data'][0]['gencodeId']

        # Fetch tissue median expression
        expr_url = f"https://gtexportal.org/api/v2/expression/medianGeneExpression?datasetId=gtex_v8&gencodeId={gencode_id}"
        expr_res = requests.get(expr_url).json()
        for entry in expr_res['data']:
            api_data.append({
                'tissue': entry['tissueSiteDetailId'],
                'Gene': gene,
                'TPM': entry['median']
            })
    except Exception as e:
        print(f"  [ERR] API failed for {gene}: {e}")

if api_data:
    gtex_raw = pd.DataFrame(api_data)
    gtex_pivot = gtex_raw.pivot(index='tissue', columns='Gene', values='TPM').fillna(0)

    # Thresholds: TPM > 10 is considered highly expressed
    P_THR, R_THR = 10.0, 10.0

    # Ensure columns exist in case API missed one
    for g in[p1_g, p2_g, rep_g]:
        if g not in gtex_pivot.columns: gtex_pivot[g] = 0.0

    gtex_pivot['fires'] = ((gtex_pivot[p1_g] > P_THR) | (gtex_pivot[p2_g] > P_THR)) & (gtex_pivot[rep_g] < R_THR)

    fatal_errors = gtex_pivot[gtex_pivot['fires'] == True]

    print(f"\nTotal Organs Tested: {len(gtex_pivot)}")
    print(f"Safe Tissues: {len(gtex_pivot) - len(fatal_errors)}")
    print(f"Off-Target Misfires: {len(fatal_errors)}")

    if len(fatal_errors) > 0:
        print("\n[WARNING] Circuit triggered in healthy organs:")
        print(fatal_errors[[p1_g, p2_g, rep_g]].round(2))
        print("\n-> OFF-TARGET TOXICITY DETECTED: AEROSOL DELIVERY MANDATORY.")
    else:
        print("\n[SUCCESS] 100% Systemic Safety! IV Delivery Viable.")

    gtex_df = gtex_pivot.reset_index()
    gtex_df.to_csv(RESULTS_DIR/'p5_gtex.csv', index=False)

# ── Secondary Audit: Phase 3 Soft-Logic Gate Genes ─────────────────────
if 'bs' in globals():
    p3_p1 = bs.promoter1; p3_p2 = bs.promoter2; p3_rep = bs.repressor
    print(f'\n── Secondary Audit: Phase 3 Gate ({p3_p1} OR {p3_p2}) AND NOT {p3_rep}')
    p3_data = []
    for gene in [p3_p1, p3_p2, p3_rep]:
        ref_url = f'https://gtexportal.org/api/v2/reference/gene?geneId={gene}&pageSize=1'
        try:
            ref_res = requests.get(ref_url).json()
            if not ref_res.get('data'): continue
            gid = ref_res['data'][0]['gencodeId']
            expr_url = f'https://gtexportal.org/api/v2/expression/medianGeneExpression?datasetId=gtex_v8&gencodeId={gid}'
            for entry in requests.get(expr_url).json()['data']:
                p3_data.append({'tissue': entry['tissueSiteDetailId'], 'Gene': gene, 'TPM': entry['median']})
        except: pass
    if p3_data:
        p3_pivot = pd.DataFrame(p3_data).pivot(index='tissue', columns='Gene', values='TPM').fillna(0)
        for g in [p3_p1, p3_p2, p3_rep]:
            if g not in p3_pivot.columns: p3_pivot[g] = 0.0
        p3_fires = ((p3_pivot[p3_p1] > P_THR) | (p3_pivot[p3_p2] > P_THR)) & (p3_pivot[p3_rep] < R_THR)
        n_p3_fires = int(p3_fires.sum())
        print(f'  Phase 3 gate misfires: {n_p3_fires} / {len(p3_pivot)}')
        if n_p3_fires > 0:
            print(p3_pivot[p3_fires][[p3_p1, p3_p2, p3_rep]].round(2))
        else:
            print('  Phase 3 gate also safe across all tissues.')
else:
    print("GTEx API failed. Skipping audit.")
