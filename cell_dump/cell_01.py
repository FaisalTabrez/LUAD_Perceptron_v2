# CELL 01 [code] - 720 chars
%pip install -q viennaRNA numpy pandas scipy matplotlib seaborn scikit-learn scanpy anndata

from google.colab import files
print("Upload TCGA-LUAD.mirna.tsv then LUAD.h5ad")
uploaded = files.upload()
for name, data in uploaded.items():
    dest = DATA_DIR / name
    dest.write_bytes(data)
    print(f"  Saved {name} -> {dest}")

# Google Drive alternative:
# from google.colab import drive; drive.mount('/content/drive')
# import shutil
# shutil.copy('/content/drive/MyDrive/YOUR/TCGA-LUAD.mirna.tsv', DATA_DIR)
# shutil.copy('/content/drive/MyDrive/YOUR/LUAD.h5ad', DATA_DIR)

print(f"miRNA TSV : {'FOUND' if MIRNA_PATH.exists() else 'MISSING'}")
print(f"scRNA h5ad: {'FOUND' if H5AD_PATH.exists()  else 'MISSING'}")
