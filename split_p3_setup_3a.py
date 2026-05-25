import json
import sys

sys.stdout.reconfigure(encoding='utf-8')

with open('LUAD_Perceptron_Colab_GPU_Recs_v3.ipynb', 'r', encoding='utf-8') as f:
    nb = json.load(f)

cells = nb['cells']

# Find the cell containing Phase 3 Setup & Phase 3A
target_idx = -1
for i, cell in enumerate(cells):
    if cell['cell_type'] == 'code':
        src = "".join(cell['source'])
        if '# ── Phase 3 Setup: Load scRNA-seq' in src and '# ── Phase 3A: Boolean gate' in src:
            target_idx = i
            break

if target_idx == -1:
    print("Could not find the target cell containing Phase 3 Setup and Phase 3A!")
    sys.exit(1)

target_src = "".join(cells[target_idx]['source'])
marker_3a = '# ── Phase 3A: Boolean gate exhaustive search ──'

if marker_3a not in target_src:
    print("Marker for Phase 3A not found in the target cell!")
    sys.exit(1)

# Split the source
part1_split = target_src.split(marker_3a)
part1 = part1_split[0].strip()
part2 = marker_3a + part1_split[1]

# We need to add a proper header to Phase 3A to match the other separated cells
part2_header = "# ══════════════════════════════════════════════════════════════════════\n" + \
               "# CELL 4A — Phase 3A: Boolean Gate Exhaustive Search\n" + \
               "# ══════════════════════════════════════════════════════════════════════\n"
part2 = part2_header + part2.strip()

# Adjust the header for the setup part
if "# CELL 4 — Phase 3:" in part1:
    part1 = part1.replace(
        "# CELL 4 — Phase 3: Single-Cell Gate Discovery & Validation",
        "# CELL 4 — Phase 3 Setup: scRNA-seq Loading & Differential Expression"
    )
elif "# CELL 4 " in part1:
    lines = part1.split('\n')
    for i, line in enumerate(lines):
        if line.startswith("# CELL 4 "):
            lines[i] = "# CELL 4 — Phase 3 Setup: scRNA-seq Loading & Differential Expression"
    part1 = "\n".join(lines)


def make_cell(source):
    return {
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": [line + '\n' for line in source.split('\n')][:-1] if source.endswith('\n') else source.split('\n')
    }

nb['cells'] = cells[:target_idx] + [
    make_cell(part1),
    make_cell(part2)
] + cells[target_idx+1:]

with open('LUAD_Perceptron_Colab_GPU_Recs_v3.ipynb', 'w', encoding='utf-8') as f:
    json.dump(nb, f, indent=1, ensure_ascii=False)

print(f"Successfully split Phase 3 Setup and Phase 3A into separate cells. Total cells now: {len(nb['cells'])}")
