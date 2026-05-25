import json, io, sys

sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8', errors='replace')

file_path = r'c:\Volume D\LUAD_Perceptron_v2\LUAD_Perceptron_Colab_GPU_Recs_v3.ipynb'
with open(file_path, 'r', encoding='utf-8') as f:
    nb = json.load(f)

print(''.join(nb['cells'][20]['source']))
