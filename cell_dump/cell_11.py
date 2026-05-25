# CELL 11 [code] - 6777 chars
import requests
import numpy as np
import scipy.sparse
import gc

# 1. STRICT CANCER DEFINITION
# We strictly target malignant epithelial cells to prevent normal-cell contamination
CANCER_LABELS={'malignant','tumor','cancer','luad','adenocarcinoma',
               'malignant epithelial','epithelial cancer','epithelial'}

print("Loading AnnData...")
adata=sc.read_h5ad(H5AD_PATH)
print(f"Cells: {adata.shape[0]:,}  Genes: {adata.shape[1]:,}")

# ── 1. STRICT LABEL ANNOTATION ──
print("Annotating Malignant vs Normal/TME cells (Strict Filtering)...")

# We use a custom function to aggressively separate Malignant Epithelium
# from Normal Epithelium and TME cells based on all available metadata.
def get_strict_label(row):
    text = " ".join([str(row.get(c, '')) for c in['author_cell_type_level_2', 'author_cell_type_level_1', 'cell_type', 'disease']]).lower()

    is_epithelial = 'epi' in text or 'epithelial' in text
    is_malignant = any(m in text for m in['malignant', 'tumor', 'cancer', 'luad', 'adenocarcinoma'])
    is_normal = any(n in text for n in['normal', 'healthy', 'adjacent', 'alveolar', 'ciliated', 'club', 'basal'])

    # If it is explicitly normal lung epithelium, it goes to the Healthy/TME pool (0)
    if is_epithelial and is_normal:
        return 0
    # If it is epithelial and malignant (or simply epithelial in a tumor core without normal tags)
    elif is_epithelial and (is_malignant or not is_normal):
        return 1
    # Everything else (T-cells, Fibroblasts, Macrophages) is TME (0)
    return 0

adata.obs['is_cancer'] = adata.obs.apply(get_strict_label, axis=1)
labels_arr = adata.obs['is_cancer'].values.astype(np.int8)

n_cancer = int(labels_arr.sum())
n_other = int((labels_arr == 0).sum())
print(f"\nStrict Targets -> Malignant={n_cancer:,}  Healthy/TME={n_other:,}")

# ── 2. GENE SYMBOL MAPPING ──
var = adata.raw.var if adata.raw is not None else adata.var
gene_names = list(var['feature_name'].values if 'feature_name' in var.columns else var.index)

if str(gene_names[0]).startswith("ENSG"):
    import requests
    print("Translating Ensembl IDs to Gene Symbols via MyGene API...")
    clean_ids = [str(eid).split('.')[0] for eid in gene_names]
    res = requests.post("https://mygene.info/v3/query", data={'q': ','.join(clean_ids), 'scopes': 'ensembl.gene', 'fields': 'symbol'})
    if res.status_code == 200:
        mapping = {x['query']: x.get('symbol', x['query']) for x in res.json()}
        gene_names = [mapping.get(eid, eid) for eid in clean_ids]

gene2col = {g: i for i, g in enumerate(gene_names)}

# ── 3. SPARSE MATRIX REFERENCE ──
X_sp = adata.raw.X if adata.raw is not None else adata.X
print(f"Sparse matrix: {X_sp.shape}  nnz={X_sp.nnz:,}")

# ── 4. COMPUTE PER-CLASS MEANS ──
CHUNK = 2000
c_sum = np.zeros(X_sp.shape[1], dtype=np.float64)
h_sum = np.zeros(X_sp.shape[1], dtype=np.float64)
c_cnt = h_cnt = 0

for start in range(0, X_sp.shape[0], CHUNK):
    end = min(start + CHUNK, X_sp.shape[0])
    chunk = np.asarray(X_sp[start:end].todense()) if scipy.sparse.issparse(X_sp) else X_sp[start:end]
    c_mask, h_mask = (labels_arr[start:end] == 1), (labels_arr[start:end] == 0)
    if c_mask.any(): c_sum += chunk[c_mask].sum(0); c_cnt += c_mask.sum()
    if h_mask.any(): h_sum += chunk[h_mask].sum(0); h_cnt += h_mask.sum()

c_mean = c_sum / max(c_cnt, 1)
h_mean = h_sum / max(h_cnt, 1)

# ── 5. DIFFERENTIAL EXPRESSION WITH ABSOLUTE EXPRESSION FILTER ──
# THE MATH FIX: A gene MUST be visibly expressed to be considered a viable sensor.
# This prevents "ghost genes" like H2BC1 from overwhelming the Elite Pool.
MIN_EXPR_CANCER = 0.5  # Gene must be actually present in the tumor
MIN_EXPR_HEALTHY = 0.5 # Gene must be actually present in the immune system

# Promoter Pool (High in Cancer, Low in TME)
fc_promoter = np.zeros_like(c_mean)
valid_promoters = c_mean > MIN_EXPR_CANCER
fc_promoter[valid_promoters] = np.log2((c_mean[valid_promoters] + 1e-4) / (h_mean[valid_promoters] + 1e-4))

# Repressor Pool (High in TME, Low in Cancer)
fc_repressor = np.zeros_like(h_mean)
valid_repressors = h_mean > MIN_EXPR_HEALTHY
fc_repressor[valid_repressors] = np.log2((h_mean[valid_repressors] + 1e-4) / (c_mean[valid_repressors] + 1e-4))

over_idx_de = np.argsort(fc_promoter)[-ELITE_OVER:][::-1]
under_idx_de = np.argsort(fc_repressor)[-ELITE_UNDER:][::-1]

over_names = [gene_names[i] for i in over_idx_de if fc_promoter[i] > 0]
under_names =[gene_names[i] for i in under_idx_de if fc_repressor[i] > 0]

print(f"DE pools filtered — Valid Promoters: {len(over_names)}  Valid Repressors: {len(under_names)}")
# ... (Resume with Extracting DE-pool to GPU as before) ...

# 7. THE API FIX: ONLY TRANSLATE THE 600 ELITE GENES
if str(over_names[0]).startswith("ENSG"):
    print("Translating Elite Pool Ensembl IDs to Gene Symbols via MyGene API...")
    def fetch_symbols(ensembl_ids):
        clean_ids =[str(eid).split('.')[0] for eid in ensembl_ids]
        res = requests.post("https://mygene.info/v3/query", data={'q': ','.join(clean_ids), 'scopes': 'ensembl.gene', 'fields': 'symbol'})
        if res.status_code == 200:
            mapping = {x['query']: x.get('symbol', x['query']) for x in res.json()}
            return [mapping.get(eid, eid) for eid in clean_ids]
        return clean_ids

    # Translate the pools
    over_names = fetch_symbols(over_names)
    under_names = fetch_symbols(under_names)

    # Safely update the master list so GPU mapping works
    for i, g in zip(over_idx_de, over_names): gene_names[i] = g
    for i, g in zip(under_idx_de, under_names): gene_names[i] = g
    print("Translation complete!")

gene2col={g:i for i,g in enumerate(gene_names)}

# 8. EXTRACT DE-POOL AS DENSE TENSOR
pool_gene_names=list(dict.fromkeys(over_names+under_names))
pool_col_idx=[gene2col[g] for g in pool_gene_names if g in gene2col]
pool_gene_names=[gene_names[i] for i in pool_col_idx]

print(f"\nExtracting {len(pool_col_idx)} DE-pool genes from sparse matrix...")
if scipy.sparse.issparse(X_sp):
    X_sp_csc=X_sp.tocsc() if not scipy.sparse.isspmatrix_csc(X_sp) else X_sp
    X_pool=np.asarray(X_sp_csc[:,pool_col_idx].todense(),dtype=np.float16)
else:
    X_pool=np.array(X_sp[:,pool_col_idx],dtype=np.float16)

# 9. MOVE TO GPU
print("Moving DE-pool matrix to GPU (float16)...")
expr_gpu   =torch.tensor(X_pool,dtype=torch.float16,device=DEVICE)
labels_gpu =torch.tensor(labels_arr.astype(np.float32),device=DEVICE)
pool_g2i   ={g:i for i,g in enumerate(pool_gene_names)}

over_names =[g for g in over_names  if g in pool_g2i]
under_names=[g for g in under_names if g in pool_g2i]
if GPU: print(f"VRAM after DE pool: {torch.cuda.memory_allocated()/1e9:.2f} GB")

# 10. CLEANUP
try:
    del X_sp_csc
except NameError:
    pass
gc.collect()
print("Sparse matrix released from CPU RAM.")
