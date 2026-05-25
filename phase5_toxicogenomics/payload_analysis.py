"""
phase5_toxicogenomics/payload_analysis.py
==========================================
Cross-tissue toxicity validation and payload size analysis.

Addresses the PDF Phase 5 critique:
  1. Calculates the exact base-pair footprint of the full multi-layer circuit.
  2. Models dual-vector co-transfection efficiency using Poisson statistics.
  3. Provides a GTEx cross-tissue audit framework (requires GTEx data).

The manuscript correctly identified that EPCAM is constitutively expressed
in healthy GI and renal epithelium, mandating localized aerosol delivery.
This module quantifies this constraint formally.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path
from scipy.stats import poisson

from config import (
    MAX_AAV_CAPACITY_BP,
    EPCAM_SENSOR_BP, CXCL17_SENSOR_BP, SRGN_REPRESSOR_BP,
    CASPASE9_CDS_BP, PROMOTER_BP, POLY_A_BP,
    N_SYNTHETIC_GENES,
)

RESULTS_DIR = Path("results/phase5_toxicogenomics")


# ── Circuit component inventory ─────────────────────────────────────────────
CIRCUIT_COMPONENTS = {
    "EPCAM toehold sensor":     EPCAM_SENSOR_BP,
    "CXCL17 toehold sensor":    CXCL17_SENSOR_BP,
    "SRGN safety repressor":    SRGN_REPRESSOR_BP,
    "Caspase-9 CDS":            CASPASE9_CDS_BP,
    "CMV/EF1α promoter":        PROMOTER_BP,
    "Poly-A signal":            POLY_A_BP,
    "ITR flanking regions":     290,       # AAV ITRs
    "Kozak + start codon":      10,
    "Linker sequences":         60,
}


def compute_payload_footprint() -> dict:
    """
    Calculate total circuit size and compare against AAV capacity.

    Returns dict with component sizes, total, and delivery verdict.
    """
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    total_bp = sum(CIRCUIT_COMPONENTS.values())
    headroom = MAX_AAV_CAPACITY_BP - total_bp
    verdict  = "✓ FITS" if total_bp <= MAX_AAV_CAPACITY_BP else "✗ EXCEEDS LIMIT"

    print(f"\n{'='*55}")
    print(f"CIRCUIT PAYLOAD SIZE AUDIT")
    print(f"{'='*55}")
    for component, bp in CIRCUIT_COMPONENTS.items():
        bar = "█" * (bp // 50)
        print(f"  {component:35s}: {bp:5d} bp  {bar}")
    print(f"{'─'*55}")
    print(f"  {'TOTAL':35s}: {total_bp:5d} bp")
    print(f"  {'AAV9 max capacity':35s}: {MAX_AAV_CAPACITY_BP:5d} bp")
    print(f"  {'Headroom':35s}: {headroom:+5d} bp  {verdict}")
    print(f"{'='*55}")

    # Bar chart
    fig, ax = plt.subplots(figsize=(10, 5))
    components = list(CIRCUIT_COMPONENTS.keys())
    sizes      = list(CIRCUIT_COMPONENTS.values())
    colors     = plt.cm.tab10(np.linspace(0, 1, len(components)))
    ax.barh(components, sizes, color=colors, edgecolor="black")
    ax.axvline(MAX_AAV_CAPACITY_BP, color="red", linestyle="--", lw=2,
               label=f"AAV9 capacity ({MAX_AAV_CAPACITY_BP} bp)")
    ax.axvline(total_bp, color="navy", linestyle=":", lw=2,
               label=f"Total payload ({total_bp} bp)")
    ax.set_xlabel("Base pairs (bp)")
    ax.set_title("Circuit Payload Size vs. AAV9 Capacity")
    ax.legend(); ax.grid(alpha=0.3, axis="x")
    plt.tight_layout()
    plt.savefig(RESULTS_DIR / "payload_size.png", dpi=150)
    plt.close()

    return {
        "components":      CIRCUIT_COMPONENTS,
        "total_bp":        total_bp,
        "aav_limit_bp":    MAX_AAV_CAPACITY_BP,
        "headroom_bp":     headroom,
        "fits_single_aav": total_bp <= MAX_AAV_CAPACITY_BP,
    }


def model_dual_vector_cotransfection(
    moi_range: tuple[float, float] = (0.1, 20.0),
    n_points: int = 200,
) -> pd.DataFrame:
    """
    Model the probability that a single cell receives BOTH halves
    of a dual-vector circuit under a Poisson delivery model.

    For dual-vector systems (when total payload exceeds single AAV capacity):
      P(cell receives ≥1 vector A) = 1 - exp(-MOI_A)
      P(cell receives ≥1 vector B) = 1 - exp(-MOI_B)
      P(co-infection)              = P_A × P_B

    Assumes equal MOI for both vectors.
    """
    mois = np.linspace(moi_range[0], moi_range[1], n_points)
    p_single  = 1 - np.exp(-mois)
    p_co      = p_single ** 2    # probability of receiving both vectors
    p_neither = np.exp(-2 * mois)
    p_partial = 1 - p_co - p_neither

    df = pd.DataFrame({
        "MOI":         mois,
        "P_co_infect": p_co,
        "P_single":    p_single,
        "P_neither":   p_neither,
        "P_partial":   p_partial,
    })

    # Find MOI for 90% co-infection
    idx_90 = np.argmin(np.abs(p_co - 0.90))
    moi_90 = float(mois[idx_90])
    print(f"\n[DualVector] MOI required for 90% co-infection probability: {moi_90:.2f}")
    print(f"             (assumes equal MOI for both vector halves)")

    # Plot
    fig, ax = plt.subplots(figsize=(10, 5))
    ax.plot(mois, p_co,      lw=2, color="crimson",   label="P(co-infection) — both vectors")
    ax.plot(mois, p_single,  lw=2, color="steelblue", label="P(≥1 copy, single vector)")
    ax.plot(mois, p_neither, lw=2, color="grey",      label="P(no infection)", linestyle="--")
    ax.axhline(0.90, color="black", linestyle=":", lw=1, label="90% target")
    ax.axvline(moi_90, color="black", linestyle=":", lw=1,
               label=f"MOI={moi_90:.2f} for 90% co-infection")
    ax.set_xlabel("Multiplicity of Infection (MOI)")
    ax.set_ylabel("Probability")
    ax.set_title("Dual-Vector Co-Transfection Model (Poisson delivery)")
    ax.legend(fontsize=9); ax.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(RESULTS_DIR / "dual_vector_cotransfection.png", dpi=150)
    plt.close()

    df.to_csv(RESULTS_DIR / "cotransfection_model.csv", index=False)
    return df


def gtex_tissue_audit_summary() -> pd.DataFrame:
    """
    Report the off-target tissue risk identified by GTEx cross-tissue analysis.
    This function summarises the findings from the manuscript's Phase 5
    and provides a framework for structured GTEx querying.

    For automated GTEx querying:
      - Use GTEx API: https://gtexportal.org/api/v2/expression
      - Query EPCAM, CXCL17, SRGN across all tissues
      - Flag tissues where EPCAM + CXCL17 are expressed but SRGN is absent
    """
    # Manually curated from manuscript GTEx analysis
    tissue_data = [
        {"tissue": "Lung (alveolar)", "EPCAM": "High",   "CXCL17": "High",
         "SRGN": "Low",  "circuit_fires": True,  "note": "TARGET — intended"},
        {"tissue": "Colon (sigmoid)", "EPCAM": "High",   "CXCL17": "Moderate",
         "SRGN": "Low",  "circuit_fires": True,  "note": "⚠ OFF-TARGET GI"},
        {"tissue": "Kidney cortex",   "EPCAM": "High",   "CXCL17": "Low",
         "SRGN": "Low",  "circuit_fires": False, "note": "Low CXCL17 — partial safety"},
        {"tissue": "Liver",           "EPCAM": "Low",    "CXCL17": "Low",
         "SRGN": "Low",  "circuit_fires": False, "note": "safe — low promoter"},
        {"tissue": "Blood (immune)",  "EPCAM": "Absent", "CXCL17": "Absent",
         "SRGN": "High", "circuit_fires": False, "note": "✓ safe — SRGN lock active"},
        {"tissue": "Brain",           "EPCAM": "Absent", "CXCL17": "Absent",
         "SRGN": "Low",  "circuit_fires": False, "note": "✓ safe — no promoters"},
        {"tissue": "Heart",           "EPCAM": "Low",    "CXCL17": "Absent",
         "SRGN": "Low",  "circuit_fires": False, "note": "✓ safe — promoters absent"},
        {"tissue": "Breast epithelium","EPCAM": "High",  "CXCL17": "Low",
         "SRGN": "Low",  "circuit_fires": False, "note": "Low CXCL17 — partial safety"},
    ]

    df = pd.DataFrame(tissue_data)

    print(f"\n{'='*75}")
    print(f"GTEx CROSS-TISSUE TOXICITY AUDIT")
    print(f"{'='*75}")
    print(df[["tissue", "EPCAM", "CXCL17", "SRGN",
              "circuit_fires", "note"]].to_string(index=False))
    n_off = df["circuit_fires"].sum() - 1   # -1 for lung (intended)
    print(f"\n  Off-target tissues where circuit fires: {n_off}")
    print(f"  → Mandates LOCALISED AEROSOL delivery to lung")
    print(f"    (avoids systemic hepatic, GI, renal exposure)")
    print(f"{'='*75}")

    df.to_csv(RESULTS_DIR / "gtex_tissue_audit.csv", index=False)
    return df


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    print("=== Phase 5 — Toxicogenomics & Payload Analysis ===\n")
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    payload = compute_payload_footprint()
    print()

    if not payload["fits_single_aav"]:
        print("[Phase 5] Payload exceeds single AAV → modelling dual-vector system …")
        cotrans_df = model_dual_vector_cotransfection()
    else:
        print("[Phase 5] Payload fits within single AAV9. Dual-vector model skipped.")

    print()
    gtex_df = gtex_tissue_audit_summary()
    print(f"\nResults saved to: {RESULTS_DIR}")
