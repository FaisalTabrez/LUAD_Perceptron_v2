import json
import sys

sys.stdout.reconfigure(encoding='utf-8')

with open('LUAD_Perceptron_Colab_GPU_Recs_v3.ipynb', 'r', encoding='utf-8') as f:
    nb = json.load(f)

for i, cell in enumerate(nb['cells']):
    if cell['cell_type'] == 'code':
        src = "".join(cell['source'])
        if 'csv.writer' in src or 'import csv' in src:
            lines = cell['source']
            if not any('import csv' in line for line in lines):
                new_lines = ['import csv\n', 'import time\n']
                # Place imports right after the header comment blocks if they exist
                insert_idx = 0
                for j, line in enumerate(lines):
                    if not line.strip().startswith('#'):
                        insert_idx = j
                        break
                cell['source'] = lines[:insert_idx] + new_lines + lines[insert_idx:]
                print(f"Patched cell {i} with import csv.")

with open('LUAD_Perceptron_Colab_GPU_Recs_v3.ipynb', 'w', encoding='utf-8') as f:
    json.dump(nb, f, indent=1, ensure_ascii=False)
