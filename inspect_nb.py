import json, sys

sys.stdout.reconfigure(encoding='utf-8')

with open('LUAD_Perceptron_Colab_GPU_Recs_v3.ipynb', 'r', encoding='utf-8') as f:
    nb = json.load(f)

cells = nb['cells']
print(f'Total cells: {len(cells)}')
print('='*80)
for i, cell in enumerate(cells):
    src = ''.join(cell['source'])
    lines = src.split('\n')
    first_line = lines[0][:120] if lines else ''
    total_lines = len(lines)
    ctype = cell['cell_type']
    # strip non-ascii for safe display
    safe_first = first_line.encode('ascii','replace').decode('ascii')
    print(f'Cell {i:02d} [{ctype:8s}] ({total_lines:4d} lines): {safe_first}')
