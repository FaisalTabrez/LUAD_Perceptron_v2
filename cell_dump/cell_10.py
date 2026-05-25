# CELL 10 [code] - 520 chars
import gc
import torch
import jax

print("Starting cleanup...")

try:
    del bool_records, soft_records, bool_df, soft_df
except:
    pass

try:
    del over_mat, under_mat, bool_over, bool_under
    del soft_expr, H_all, over_H, under_H
except:
    pass

jax.clear_caches()

print("Running garbage collection...")
gc.collect(1)

print("Clearing CUDA cache...")
torch.cuda.empty_cache()

free_mem, total_mem = torch.cuda.mem_get_info()

print(f"Done. Available VRAM: {free_mem / 1e9:.2f} GB / {total_mem / 1e9:.2f} GB")