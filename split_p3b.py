import json
import sys

sys.stdout.reconfigure(encoding='utf-8')

with open('LUAD_Perceptron_Colab_GPU_Recs_v3.ipynb', 'r', encoding='utf-8') as f:
    nb = json.load(f)

cells = nb['cells']

# Find the Phase 3 cell
phase3_idx = -1
for i, cell in enumerate(cells):
    if cell['cell_type'] == 'code':
        src = "".join(cell['source'])
        if '# CELL 4 — Phase 3: Single-Cell Gate Discovery' in src:
            phase3_idx = i
            break

if phase3_idx == -1:
    print("Could not find Phase 3 cell!")
    sys.exit(1)

phase3_src = "".join(cells[phase3_idx]['source'])

# The markers we used earlier
marker_3b = '# ── Phase 3B: Soft-logic (continuous Hill) gate search ──'
marker_cleanup = '# ── Memory cleanup after heavy GPU search ──'

if marker_3b not in phase3_src or marker_cleanup not in phase3_src:
    print("Markers not found in Phase 3 cell!")
    sys.exit(1)

part1_split = phase3_src.split(marker_3b)
part1 = part1_split[0]
rem = marker_3b + part1_split[1]

part2_split = rem.split(marker_cleanup)
part2 = part2_split[0]
part3 = marker_cleanup + part2_split[1]

# part1 ends with \n\n, let's just keep the formatting clean
def make_cell(source):
    return {
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": [line + '\n' for line in source.split('\n')][:-1] if source.endswith('\n') else source.split('\n')
    }

# Also let's fix the header for the parts
part2 = "# ══════════════════════════════════════════════════════════════════════\n" + \
        "# CELL 4B — Phase 3B: Soft-logic (Continuous Hill) Gate Search\n" + \
        "# ══════════════════════════════════════════════════════════════════════\n" + \
        part2.strip()

part3 = "# ══════════════════════════════════════════════════════════════════════\n" + \
        "# CELL 4C — Phase 3: Cleanup & Analysis (False-Positives & Head-to-Head)\n" + \
        "# ══════════════════════════════════════════════════════════════════════\n" + \
        part3.strip()

# Replace the single cell with the three new cells
nb['cells'] = cells[:phase3_idx] + [
    make_cell(part1.strip()),
    make_cell(part2),
    make_cell(part3)
] + cells[phase3_idx+1:]

with open('LUAD_Perceptron_Colab_GPU_Recs_v3.ipynb', 'w', encoding='utf-8') as f:
    json.dump(nb, f, indent=1, ensure_ascii=False)

print(f"Successfully split Phase 3 cell into 3 cells. Total cells now: {len(nb['cells'])}")
