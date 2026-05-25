import json
import sys

sys.stdout.reconfigure(encoding='utf-8')

with open('LUAD_Perceptron_Colab_GPU_Recs_v3.ipynb', 'r', encoding='utf-8') as f:
    nb = json.load(f)

for i, cell in enumerate(nb['cells']):
    if cell['cell_type'] == 'code':
        src = cell['source']
        if any('def load_csv(' in line for line in src):
            for j, line in enumerate(src):
                if 'return pd.read_csv(p) if p.exists() else None' in line:
                    src[j] = "    try:\n        return pd.read_csv(p) if p.exists() else None\n    except Exception:\n        return None\n"
                    print(f"Patched load_csv in cell {i+1}")
            cell['source'] = src
            break

with open('LUAD_Perceptron_Colab_GPU_Recs_v3.ipynb', 'w', encoding='utf-8') as f:
    json.dump(nb, f, indent=1, ensure_ascii=False)

