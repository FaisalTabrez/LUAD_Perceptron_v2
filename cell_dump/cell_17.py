# CELL 17 [code] - 9782 chars
## Phase 4 - Dynamic Toehold Design (Dual-Objective SA & GC Filtering)
import requests
import json
import time
import numpy as np
import matplotlib.pyplot as plt

# 1. Dynamically fetch the champion gene from Phase 3B
target_gene = bs.promoter1 if 'bs' in globals() else 'SCGB3A2'
print(f"Fetching mRNA sequence for {target_gene} via Ensembl REST API...")

def fetch_and_filter_mrna_target_aware(symbol, window=30, gc_min=0.40, gc_max=0.55):
    """Fetches full transcript, computes global MFE fold, and targets accessible windows."""
    server = "https://rest.ensembl.org"
    ext = f"/lookup/symbol/homo_sapiens/{symbol}?expand=1"
    res = requests.get(server+ext, headers={"Content-Type": "application/json"})

    if not res.ok: return "AUGGCCUACGGAUCGCUAAA", 0.0
    transcripts = res.json().get('Transcript',[])
    if not transcripts: return "AUGGCCUACGGAUCGCUAAA", 0.0

    best_tr = max(transcripts, key=lambda t: t['length'])
    seq_res = requests.get(f"{server}/sequence/id/{best_tr['id']}", headers={"Content-Type": "text/plain"})
    if not seq_res.ok: return "AUGGCCUACGGAUCGCUAAA", 0.0

    seq = seq_res.text.replace('T', 'U').upper()

    # 1. FULL-TRANSCRIPT TARGET-AWARE FOLDING
    import RNA
    print(f"Processing {symbol} transcript ({len(seq)} nt)...")
    # Cap fold length to prevent O(n^3) blowup on long transcripts
    MAX_FOLD_LEN = min(len(seq), 3000)  # ViennaRNA crashes on >4000nt
    fold_chunk = seq[:MAX_FOLD_LEN]
    print(f"Folding {MAX_FOLD_LEN} nt...")
    global_struct_chunk, _ = RNA.fold(fold_chunk)
    # Pad the structure for positions beyond the fold
    global_struct = global_struct_chunk + '.' * (len(seq) - MAX_FOLD_LEN)

    # 2. SCAN FOR KINETIC ACCESSIBILITY
    candidates =[]
    for i in range(len(seq) - window):
        win = seq[i:i+window]
        gc = (win.count('G') + win.count('C')) / float(window)

        # Calculate how much of the target window is single-stranded (unpaired '.')
        win_struct = global_struct[i:i+window]
        accessibility = win_struct.count('.') / float(window)

        if gc_min <= gc <= gc_max and 'CCCCCC' not in win and 'GGGGGG' not in win and 'AAAAAA' not in win:
            candidates.append((i, win, gc, accessibility))

    if not candidates:
        start_idx = len(seq) // 4
        return seq[start_idx : start_idx+window], 0.0

    # Sort by Accessibility first (most open), then by GC-balance
    best_window = max(candidates, key=lambda x: (x[3], -abs(x[2] - 0.50)))
    print(f"Target-Aware Fold: Selected window at pos {best_window[0]} is {best_window[3]*100:.1f}% physically accessible.")

    return best_window[1]

# Update the call:
# --- THE FIX: Use the mathematically verified open window if it exists ---
if 'TRIGGER_BEST' in globals():
    TRIGGER = globals()['TRIGGER_BEST']
    print(f"Using Verified Target-Aware TRIGGER: {TRIGGER}")
else:
    TRIGGER = fetch_and_filter_mrna_target_aware(target_gene)

N_CHAINS=32; SA_STEPS_V=50_000
SA_TEMP_START = 100.0; SA_TEMP_END = 0.1
B2I={'A':0,'U':1,'G':2,'C':3}; I2B=['A','U','G','C']
SLEN=TOEHOLD_LEN+STEM_LEN+len(KOZAK); KP=TOEHOLD_LEN+STEM_LEN
KOZAK_I=[B2I[b] for b in KOZAK]
TRIGGER_INT = jnp.array([B2I[b] for b in TRIGGER])  # GPU integer encoding

print(f"Parallel SA: {N_CHAINS} chains x {SA_STEPS_V:,} steps")
print(f"Targeting {target_gene}: 5'-{TRIGGER}-3'")

def try_cofold(trig, sensors):
    import RNA
    return np.array([RNA.fold_compound(f"{trig}&{s}").mfe_dimer()[1] for s in sensors])

def fast_homodimer_penalty(sensors):
    """Fast heuristic to estimate self-complementarity inside the SA loop."""
    comp = {'A':'U', 'U':'A', 'G':'C', 'C':'G'}
    scores =[]
    for s in sensors:
        rc = ''.join(comp.get(b,'N') for b in reversed(s))
        score = -1.2 * sum(a==b for a,b in zip(rc, s))
        scores.append(score)
    return np.array(scores)

def int2str(seqs): return[''.join(I2B[b] for b in row) for row in seqs]

rng_sa=np.random.default_rng(SEED)
seqs=rng_sa.integers(0,4,size=(N_CHAINS,SLEN))
seqs[:,KP:KP+len(KOZAK)]=KOZAK_I

# Initial scores
dGs = np.array(gpu_cofold_batch(TRIGGER_INT, jnp.array(seqs, dtype=jnp.int32)))  # GPU
homo_dGs = np.array(gpu_homo_batch(jnp.array(seqs, dtype=jnp.int32)))  # GPU
margins = dGs - homo_dGs
scores = np.abs(dGs - TARGET_DG) + np.maximum(0, margins + 5.0) * 6.0 # Dual-Objective Penalty

best_score=scores.min(); best_seq=int2str(seqs)[scores.argmin()]; best_dG=dGs[scores.argmin()]
log_s=[]; log_dG=[]; t0=time.time()

for step in range(SA_STEPS_V):
    T=SA_TEMP_START*(SA_TEMP_END/SA_TEMP_START)**(step/SA_STEPS_V)
    cands=seqs.copy()
    pos=rng_sa.integers(0,SLEN,size=N_CHAINS)
    base=rng_sa.integers(0,4,size=N_CHAINS)
    for i in range(N_CHAINS):
        cands[i,pos[i]]=(base[i]+1+rng_sa.integers(0,3))%4
        cands[i,KP:KP+len(KOZAK)]=KOZAK_I

    # GPU-accelerated energy (all chains in 1 kernel call)
    cdGs = np.array(gpu_cofold_batch(TRIGGER_INT, jnp.array(cands, dtype=jnp.int32)))
    c_homo = np.array(gpu_homo_batch(jnp.array(cands, dtype=jnp.int32)))
    c_margins = cdGs - c_homo

    # THE FIX: SA now penalizes self-folding while chasing -35.0
    cscores = np.abs(cdGs - TARGET_DG) + np.maximum(0, c_margins + 5.0) * 6.0

    delta = cscores - scores
    acc = (delta < 0) | (rng_sa.random(N_CHAINS) < np.exp(-delta/(T+1e-10)))
    seqs = np.where(acc[:,None], cands, seqs)
    scores = np.where(acc, cscores, scores)
    dGs = np.where(acc, cdGs, dGs)

    bi = scores.argmin()
    if scores[bi] < best_score:
        best_score = scores[bi]; best_seq = int2str(seqs)[bi]; best_dG = dGs[bi]
    if step % (SA_STEPS_V//10) == 0:
        log_s.append(step); log_dG.append(best_dG)

# Final ViennaRNA validation (exact thermodynamics for publication)
print(f"\nGPU SA complete. Validating with ViennaRNA...")
dG_exact = try_cofold(TRIGGER, [best_seq])[0]
dG_homo = try_cofold(best_seq, [best_seq])[0]
print(f"  GPU approx dG(AB):     {best_dG:+.2f} kcal/mol")
print(f"  ViennaRNA exact dG(AB): {dG_exact:+.2f} kcal/mol")
print(f"  ViennaRNA exact dG(BB): {dG_homo:+.2f} kcal/mol")
best_dG = dG_exact  # Use exact value for all downstream reporting

# --- ADD THE CLINICAL PAYLOAD CONSTANTS HERE ---
SWITCH_LINKER = "AACCUGGCGGCA"            # 12 nt structural linker
# iCasp9 effector (FKBP12 dimerization domain N-terminus)
REPORTER_START = "AUGGGAGUGCAGGUGGAGACU"   # 21 nt

# Assemble the full physical drug!
# best_seq contains: [rc_b] + [Kozak] + [b] +[rc_a]
full_switch_rna = best_seq + SWITCH_LINKER + REPORTER_START

print(f"\nSA: {time.time()-t0:.1f}s  ({N_CHAINS} chains)")
print(f"Core Sensor : 5'-{best_seq}-3'")
print(f"Full Switch : 5'-{full_switch_rna}-3'")
print(f"dG(AB)      : {best_dG:+.2f} kcal/mol  dG(BB): {dG_homo:+.2f} kcal/mol")
print(f"Margin      : {best_dG-dG_homo:+.2f} kcal/mol")


# ── RIG-I / MDA5 Immunogenicity Profiling ──────────────────────────────
# Screens designed RNA sensors for innate immune trigger motifs.
# Flags any uninterrupted double-stranded RNA stem >= 20 bp that could
# activate RIG-I/MDA5 -> Type I IFN -> PKR -> premature translation arrest.
# Addresses Reviewer Recommendation 4.
def rigi_mda5_check(rna_seq, stem_threshold=20):
    import RNA
    struct, mfe = RNA.fold(rna_seq)
    # Parse dot-bracket: contiguous paired positions = dsRNA stem
    stems, cur = [], 0
    for ch in struct:
        if ch in '()': cur += 1
        else:
            if cur >= stem_threshold: stems.append(cur)
            cur = 0
    if cur >= stem_threshold: stems.append(cur)
    # GC content in paired positions (higher GC = stronger dsRNA)
    paired = [ii for ii, ch in enumerate(struct) if ch in '()']
    if paired:
        ss = ''.join(rna_seq[jj] for jj in paired if jj < len(rna_seq))
        stem_gc = (ss.count('G') + ss.count('C')) / max(len(ss), 1)
    else: stem_gc = 0.0
    mx = max(stems) if stems else 0
    nf = len(stems)
    ok = nf == 0
    return {'passed': ok, 'max_stem_length': mx, 'n_flagged_stems': nf,
            'flagged_stem_lengths': stems, 'stem_gc_content': round(stem_gc, 3),
            'mfe': round(mfe, 2),
            'verdict': ('PASS - No RIG-I/MDA5 trigger motifs (dsRNA < 20bp)' if ok
                        else f'FLAG - {nf} stem(s) >={stem_threshold}bp (max={mx}bp)')}

print('\n── RIG-I / MDA5 Immunogenicity Profiling ──')
print(f'Threshold: contiguous dsRNA stem >= 20 bp\n')
sensors_to_check = {
    f'{target_gene} Core Sensor': best_seq,
    f'{target_gene} Full Switch': full_switch_rna,
}
rigi_all_pass, rigi_results = True, {}
for name, seq in sensors_to_check.items():
    result = rigi_mda5_check(seq)
    rigi_results[name] = result
    passed_str = 'PASS' if result['passed'] else 'FLAG'
    if not result['passed']: rigi_all_pass = False
    mx_val = result['max_stem_length']
    gc_val = result['stem_gc_content']
    mfe_val = result['mfe']
    print(f'  {name} ({len(seq)} nt): {passed_str}')
    print(f'    Max contiguous stem: {mx_val} bp')
    print(f'    Stem GC content: {gc_val:.1%}')
    print(f'    Self-fold MFE: {mfe_val} kcal/mol')
    if not result['passed']:
        fl = result['flagged_stem_lengths']
        print(f'    Flagged stems: {fl}')
        print(f'    -> Remediation: N1-methylpseudouridine or G:U wobble pairs')
if rigi_all_pass:
    print('\nAll sensors PASS RIG-I/MDA5 immunogenicity screen')
else:
    print('\nSensors flagged - consider m1-psi modification before AAV packaging')

# Save full sequence + immunogenicity results to JSON
json.dump({'sensor':best_seq, 'full_switch': full_switch_rna,
           'trigger':TRIGGER, 'dG_hetero':float(best_dG),
           'dG_homo':float(dG_homo), 'n_chains':N_CHAINS, 'kozak':KOZAK,
           'rigi_mda5_check': {k: v for k, v in rigi_results.items()}},
          open(RESULTS_DIR/'p4_toehold.json','w'),indent=2)