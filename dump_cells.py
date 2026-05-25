import json, sys, os

sys.stdout.reconfigure(encoding='utf-8')

with open('LUAD_Perceptron_Colab_GPU_Recs_v3.ipynb', 'r', encoding='utf-8') as f:
    nb = json.load(f)

cells = nb['cells']
os.makedirs('cell_dump', exist_ok=True)

for i, cell in enumerate(cells):
    src = ''.join(cell['source'])
    with open(f'cell_dump/cell_{i:02d}.py', 'w', encoding='utf-8') as out:
        out.write(f'# CELL {i:02d} [{cell["cell_type"]}] - {len(src)} chars\n')
        out.write(src)

print(f"Dumped {len(cells)} cells to cell_dump/")
