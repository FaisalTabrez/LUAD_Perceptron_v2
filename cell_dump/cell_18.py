# CELL 18 [code] - 7773 chars
# ══════════════════════════════════════════════════════════════════════
# Phase 4B — Multi-Target Toehold Design
# Runs the dual-objective SA for ALL genes needed by both circuits:
#   AI circuit:          EHF (activator 1), TMC5 (activator 2), SRGN (repressor)
#   Literature circuit:  SCGB3A2 (activator 1), TOX3 already done
# ══════════════════════════════════════════════════════════════════════
import requests, json, time
import numpy as np

print("Phase 4B — Multi-Target Toehold Sensor Design")
print("="*60)
print("Designing sensors for: EHF, TMC5, SRGN (AI circuit) + SCGB3A2, TOX3, IGLC2 (literature circuit)")

TARGETS = [
    ("EHF",    "AI circuit — activating sensor 1"),
    ("TMC5",   "AI circuit — activating sensor 2"),
    ("SRGN",   "AI circuit — safety repressor (toehold repressor architecture)"),
    ("SCGB3A2","Literature circuit — activating sensor 1"),
    ("TOX3",   "Literature circuit — activating sensor 2"),
    ("IGLC2",  "Literature circuit — safety repressor (toehold repressor architecture)"),
]

# Reuse the full SA machinery from Phase 4 (already defined above)
# We just call it for each new target
toehold_results_multi = {}

for gene, role in TARGETS:
    print(f"\n{'─'*50}")
    print(f"Target: {gene} ({role})")
    print(f"{'─'*50}")

    try:
        # Fetch and filter trigger window using the target-aware accessibility scan
        TRIGGER_gene = fetch_and_filter_mrna_target_aware(gene)
        gc = (TRIGGER_gene.count('G') + TRIGGER_gene.count('C')) / len(TRIGGER_gene)
        print(f"Trigger: 5\'- {TRIGGER_gene} -3\'  GC={gc:.2f}")
        TRIGGER_gene_INT = jnp.array([B2I[b] for b in TRIGGER_gene])  # GPU encoding

        # Run 32-chain SA (same hyperparameters as Phase 4)
        rng_sa = np.random.default_rng(SEED + hash(gene) % 10000)
        seqs   = rng_sa.integers(0, 4, size=(N_CHAINS, SLEN))
        KOZAK_I = [B2I[b] for b in KOZAK]
        seqs[:, KP:KP+len(KOZAK)] = KOZAK_I

        dGs       = np.array(gpu_cofold_batch(TRIGGER_gene_INT, jnp.array(seqs, dtype=jnp.int32)))
        homo_dGs  = np.array(gpu_homo_batch(jnp.array(seqs, dtype=jnp.int32)))
        margins   = dGs - homo_dGs
        scores    = np.abs(dGs - TARGET_DG) + np.maximum(0, margins + 5.0) * 6.0

        best_score = scores.min()
        best_seq   = int2str(seqs)[scores.argmin()]
        best_dG    = dGs[scores.argmin()]
        best_homo  = homo_dGs[scores.argmin()]
        log_dG     = [best_dG]
        t0 = time.time()

        for step in range(SA_STEPS_V):
            T = SA_TEMP_START * (SA_TEMP_END / SA_TEMP_START) ** (step / SA_STEPS_V)
            cands = seqs.copy()
            pos  = rng_sa.integers(0, SLEN, size=N_CHAINS)
            base = rng_sa.integers(0, 4, size=N_CHAINS)
            for i in range(N_CHAINS):
                cands[i, pos[i]] = (base[i] + 1 + rng_sa.integers(0, 3)) % 4
                cands[i, KP:KP+len(KOZAK)] = KOZAK_I

            c_dGs    = np.array(gpu_cofold_batch(TRIGGER_gene_INT, jnp.array(cands, dtype=jnp.int32)))
            c_homo   = np.array(gpu_homo_batch(jnp.array(cands, dtype=jnp.int32)))
            c_scores = np.abs(c_dGs - TARGET_DG) + np.maximum(0, (c_dGs - c_homo) + 5.0) * 6.0

            delta = c_scores - scores
            accept = (delta < 0) | (rng_sa.random(N_CHAINS) < np.exp(-delta / (T + 1e-9)))
            seqs[accept]   = cands[accept]
            scores[accept] = c_scores[accept]
            dGs[accept]    = c_dGs[accept]
            homo_dGs[accept] = c_homo[accept]

            best_idx = scores.argmin()
            if scores[best_idx] < best_score:
                best_score = scores[best_idx]
                best_seq   = int2str(seqs)[best_idx]
                best_dG    = dGs[best_idx]
                best_homo  = homo_dGs[best_idx]

            if (step + 1) % 10000 == 0:
                log_dG.append(best_dG)
                print(f"  Step {step+1:>6,}  best dG = {best_dG:.2f}  T = {T:.3f}")

        # ── ViennaRNA Polishing ──────────────────────────────────────────
        # GPU SA found the best candidate. Now ViennaRNA evaluates ALL 32
        # chain endpoints + 200 random mutants to find the sequence with
        # the best *exact* thermodynamic margin (dG_AB - dG_BB < -5).
        print(f"  ViennaRNA polishing: evaluating {N_CHAINS} chain endpoints + 200 mutants...")
        t_polish = time.time()

        # 1. Score all 32 chain endpoints with ViennaRNA
        all_strs = int2str(seqs)
        all_dG_AB = try_cofold(TRIGGER_gene, all_strs)
        all_dG_BB = np.array([try_cofold(s, [s])[0] for s in all_strs])
        all_margins = all_dG_AB - all_dG_BB
        all_vienna_scores = np.abs(all_dG_AB - TARGET_DG) + np.maximum(0, all_margins + 5.0) * 6.0

        # 2. Generate 200 single-point mutants from the GPU best
        best_int = np.array([B2I[b] for b in best_seq])
        mut_seqs = np.tile(best_int, (200, 1))
        for mi in range(200):
            mpos = rng_sa.integers(0, SLEN)
            mut_seqs[mi, mpos] = (mut_seqs[mi, mpos] + rng_sa.integers(1, 4)) % 4
            mut_seqs[mi, KP:KP+len(KOZAK)] = KOZAK_I
        mut_strs = int2str(mut_seqs)
        mut_dG_AB = try_cofold(TRIGGER_gene, mut_strs)
        mut_dG_BB = np.array([try_cofold(s, [s])[0] for s in mut_strs])
        mut_margins = mut_dG_AB - mut_dG_BB
        mut_vienna_scores = np.abs(mut_dG_AB - TARGET_DG) + np.maximum(0, mut_margins + 5.0) * 6.0

        # 3. Pick overall best from chains + mutants
        pool_strs    = all_strs + mut_strs
        pool_dG_AB   = np.concatenate([all_dG_AB, mut_dG_AB])
        pool_dG_BB   = np.concatenate([all_dG_BB, mut_dG_BB])
        pool_margins = np.concatenate([all_margins, mut_margins])
        pool_scores  = np.concatenate([all_vienna_scores, mut_vienna_scores])

        winner_idx = pool_scores.argmin()
        best_seq  = pool_strs[winner_idx]
        best_dG   = pool_dG_AB[winner_idx]
        best_homo = pool_dG_BB[winner_idx]
        margin    = pool_margins[winner_idx]

        n_favourable = (pool_margins < -5).sum()
        print(f"  Polish: {n_favourable}/{len(pool_strs)} candidates with margin < -5 kcal/mol")
        print(f"  Winner: dG(AB)={best_dG:+.2f} dG(BB)={best_homo:+.2f} margin={margin:+.2f}")
        print(f"  Polish time: {time.time()-t_polish:.0f}s")
        verdict = "✓ Favourable" if margin < -5 else "⚠ Marginal" if margin < 0 else "✗ Non-functional"

        # Full switch sequence (with Kozak)
        full_switch = best_seq

        toehold_results_multi[gene] = {
            "gene":     gene,
            "role":     role,
            "trigger":  TRIGGER_gene,
            "sensor":   best_seq,
            "dG_AB":    round(best_dG, 2),
            "dG_BB":    round(best_homo, 2),
            "margin":   round(margin, 2),
            "gc_trigger": round(gc, 2),
            "verdict":  verdict,
        }

        print(f"\n  ✓ {gene} COMPLETE")
        print(f"  Sensor:  5\'-{best_seq}-3\'")
        print(f"  Trigger: 5\'-{TRIGGER_gene}-3\'")
        print(f"  dG(AB)={best_dG:.2f}  dG(BB)={best_homo:.2f}  Margin={margin:.2f}  {verdict}")
        print(f"  Time: {time.time()-t0:.0f}s")

    except Exception as e:
        print(f"  ✗ {gene} failed: {e}")
        toehold_results_multi[gene] = {"gene": gene, "role": role, "error": str(e)}

# Save combined results
import pandas as pd
rows = []
for g, r in toehold_results_multi.items():
    if "error" not in r:
        rows.append(r)
df_multi = pd.DataFrame(rows)
df_multi.to_csv(RESULTS_DIR / "p4b_multi_toehold.csv", index=False)

print("\n" + "="*60)
print("Phase 4B SUMMARY")
print("="*60)
if rows:
    print(df_multi[["gene","dG_AB","dG_BB","margin","verdict"]].to_string(index=False))


print("All sensor data available in toehold_results_multi dict")
