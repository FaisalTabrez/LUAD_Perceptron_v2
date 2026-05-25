import json
import sys

sys.stdout.reconfigure(encoding='utf-8')

with open('LUAD_Perceptron_Colab_GPU_Recs_v3.ipynb', 'r', encoding='utf-8') as f:
    nb = json.load(f)

for i, cell in enumerate(nb['cells']):
    if cell['cell_type'] == 'code':
        src = "".join(cell['source'])
        if '# ── Phase 3 Setup: Load scRNA-seq' in src or 'adata=sc.read_h5ad' in src:
            # We found Phase 3 setup. Let's add standard library imports if missing.
            lines = cell['source']
            new_lines = []
            for line in lines:
                new_lines.append(line)
                if 'import scipy.sparse' in line or 'import gc' in line:
                    new_lines.append('import scanpy as sc\n')
                    new_lines.append('from pathlib import Path\n')
                    new_lines.append("if 'H5AD_PATH' not in globals(): H5AD_PATH = Path('data/LUAD.h5ad')\n")
            
            # Remove any duplicates we just created if we run it multiple times
            final_lines = []
            for line in new_lines:
                if line not in final_lines or not line.strip().startswith('import'):
                    final_lines.append(line)
                    
            cell['source'] = final_lines
            print(f"Patched cell {i+1} with missing imports.")
            break

with open('LUAD_Perceptron_Colab_GPU_Recs_v3.ipynb', 'w', encoding='utf-8') as f:
    json.dump(nb, f, indent=1, ensure_ascii=False)
