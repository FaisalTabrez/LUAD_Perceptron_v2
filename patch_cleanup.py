import json
import sys

sys.stdout.reconfigure(encoding='utf-8')

with open('LUAD_Perceptron_Colab_GPU_Recs_v3.ipynb', 'r', encoding='utf-8') as f:
    nb = json.load(f)

for i, cell in enumerate(nb['cells']):
    if cell['cell_type'] == 'code':
        src = cell['source']
        if any('del soft_expr, H_all, over_H, under_H' in line for line in src):
            for j, line in enumerate(src):
                if 'del soft_expr, H_all, over_H, under_H' in line:
                    src[j] = line.replace('del soft_expr, H_all, over_H, under_H', 'del soft_expr, H_all')
                    print(f"Patched cell {i+1} Memory Cleanup to avoid deleting over_H, under_H")
            cell['source'] = src
            break

with open('LUAD_Perceptron_Colab_GPU_Recs_v3.ipynb', 'w', encoding='utf-8') as f:
    json.dump(nb, f, indent=1, ensure_ascii=False)
