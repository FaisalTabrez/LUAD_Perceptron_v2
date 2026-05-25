# CELL 20 [code] - 9211 chars
# ══════════════════════════════════════════════════════════════════════
# Phase 4D — Multi-Target mRNA Accessibility (AI Circuit Genes)
# Applies the same ViennaRNA full-transcript accessibility scan to
# all AI circuit genes: EHF, TMC5, SRGN
# Validates that designed trigger windows are physically accessible
# in the context of each gene's endogenous mRNA secondary structure.
# ══════════════════════════════════════════════════════════════════════
import requests, numpy as np, matplotlib.pyplot as plt, pandas as pd
import json as _json
import time

print('Phase 4D — Multi-Target mRNA Accessibility')
print('='*60)
print('Scanning circuit genes: EHF, TMC5, SRGN, TOX3, IGLC2')
print('Using ViennaRNA base pair probability for accessibility\n')

# ── Genes to scan ─────────────────────────────────────────────────────
AI_GENES = [
    ('EHF',  'AI circuit activator 1'),
    ('TMC5', 'AI circuit activator 2'),
    ('SRGN', 'AI circuit repressor'),
    ('TOX3', 'Literature circuit activator 2'),
    ('IGLC2', 'Literature circuit repressor'),
]

# Get designed triggers from Phase 4B results if available
def get_designed_trigger(gene):
    if 'toehold_results_multi' in globals() and gene in toehold_results_multi:
        r = toehold_results_multi[gene]
        if 'trigger' in r:
            return r['trigger']
    return None

def fetch_full_mrna_multi(symbol):
    """Fetch full mRNA sequence from Ensembl REST API."""
    server = 'https://rest.ensembl.org'
    try:
        res = requests.get(f'{server}/lookup/symbol/homo_sapiens/{symbol}?expand=1',
                           headers={'Content-Type':'application/json'}, timeout=20)
        if not res.ok: return None, None
        transcripts = res.json().get('Transcript',[])
        if not transcripts: return None, None
        best = max(transcripts, key=lambda t: t['length'])
        seq_res = requests.get(f'{server}/sequence/id/{best["id"]}',
                               headers={'Content-Type':'text/plain'}, timeout=20)
        if not seq_res.ok: return None, None
        return seq_res.text.replace('T','U').upper().strip(), best['id']
    except Exception as e:
        print(f'  Ensembl fetch failed: {e}')
        return None, None

TRIG_LEN = 30
all_acc_results = []

try:
    import RNA

    fig, axes = plt.subplots(len(AI_GENES), 1, figsize=(14, 3.5 * len(AI_GENES)))
    if len(AI_GENES) == 1: axes = [axes]

    for gi, (gene, role) in enumerate(AI_GENES):
        print(f'\n{"─"*55}')
        print(f'{gene} — {role}')
        print(f'{"─"*55}')

        t0 = time.time()
        full_mrna, tr_id = fetch_full_mrna_multi(gene)
        if full_mrna is None:
            print(f'  Could not fetch {gene} mRNA — skipping')
            all_acc_results.append({'gene': gene, 'role': role, 'verdict': 'FETCH_FAILED'})
            axes[gi].text(0.5, 0.5, f'{gene}: mRNA fetch failed', ha='center', va='center',
                          transform=axes[gi].transAxes, fontsize=14)
            continue

        print(f'  Transcript: {tr_id}  Length: {len(full_mrna)} nt')

        # Fold up to 3000 nt for accessibility (ViennaRNA RAM limit)
        MAX_FOLD = min(len(full_mrna), 3000)  # Capped to prevent ViennaRNA crash
        fold_seq = full_mrna[:MAX_FOLD]
        print(f'  Folding {len(fold_seq)} nt...')

        fc = RNA.fold_compound(fold_seq)
        fc.mfe()
        fc.pf()
        bpp = fc.bpp()
        N = len(fold_seq)

        unpaired = np.ones(N)
        for ii in range(1, N+1):
            for jj in range(ii+1, N+1):
                p = bpp[ii][jj]
                if p > 0:
                    unpaired[ii-1] -= p
                    unpaired[jj-1] -= p
        unpaired = np.clip(unpaired, 0, 1)

        # Scan all 30 nt windows
        best_score, best_pos, best_seq_w = -1, 0, ''
        for wi in range(N - TRIG_LEN):
            win = fold_seq[wi:wi+TRIG_LEN]
            win_rna = win.replace('T','U')
            gc = (win.count('G') + win.count('C')) / TRIG_LEN
            if not (0.40 <= gc <= 0.55): continue
            if any(ch*6 in win for ch in 'AUCG'): continue
            mean_unp = float(unpaired[wi:wi+TRIG_LEN].mean())
            score = mean_unp - abs(gc - 0.50) * 0.5
            if score > best_score:
                best_score, best_pos, best_seq_w = score, wi, win_rna

        # Compute accessibility metrics
        trig_unp = unpaired[best_pos:best_pos+TRIG_LEN]
        mean_acc = float(trig_unp.mean())
        min_acc = float(trig_unp.min())
        gc_best = (best_seq_w.count('G') + best_seq_w.count('C')) / TRIG_LEN
        verdict = 'ACCESSIBLE' if mean_acc >= 0.7 else 'PARTIAL' if mean_acc >= 0.4 else 'OCCLUDED'
        symbol = 'V' if mean_acc >= 0.7 else '?' if mean_acc >= 0.4 else 'X'

        # Check if Phase 4B designed a trigger for this gene
        designed_trig = get_designed_trigger(gene)
        designed_acc = None
        designed_pos = None
        if designed_trig:
            trig_dna = designed_trig.replace('U','T')
            mrna_dna = full_mrna.replace('U','T')
            dpos = mrna_dna.find(trig_dna)
            if dpos == -1:
                best_m, best_dp = 0, 0
                for di in range(min(len(mrna_dna)-30, N)):
                    m = sum(a==b for a,b in zip(mrna_dna[di:di+30], trig_dna))
                    if m > best_m: best_m, best_dp = m, di
                dpos = best_dp
            if dpos + TRIG_LEN <= N:
                designed_acc = float(unpaired[dpos:dpos+TRIG_LEN].mean())
                designed_pos = dpos

        print(f'  Best accessible window:')
        print(f'    Position: {best_pos} of {N} nt')
        print(f'    Sequence: 5\'-{best_seq_w}-3\'')
        print(f'    GC: {gc_best:.2f}  Mean acc: {mean_acc:.3f}  Min: {min_acc:.3f}  [{symbol}] {verdict}')
        if designed_acc is not None:
            d_verdict = 'ACCESSIBLE' if designed_acc >= 0.7 else 'PARTIAL' if designed_acc >= 0.4 else 'OCCLUDED'
            print(f'  Phase 4B trigger (pos {designed_pos}): acc={designed_acc:.3f} ({d_verdict})')

        print(f'  Completed in {time.time()-t0:.1f}s')

        result = {
            'gene': gene, 'role': role, 'transcript_id': tr_id,
            'mrna_length': len(full_mrna), 'folded_length': N,
            'best_trigger_pos': best_pos, 'best_trigger_seq': best_seq_w,
            'best_trigger_gc': round(gc_best, 3),
            'mean_accessibility': round(mean_acc, 4),
            'min_accessibility': round(min_acc, 4),
            'verdict': verdict,
        }
        if designed_acc is not None:
            result['designed_trigger_pos'] = designed_pos
            result['designed_trigger_acc'] = round(designed_acc, 4)
        all_acc_results.append(result)

        # Plot accessibility profile
        ax = axes[gi]
        positions = np.arange(N)
        ax.bar(positions, unpaired, width=1, color='steelblue', alpha=0.7)
        ax.axhline(0.7, color='green', ls='--', lw=1.5, label='Accessible (0.7)')
        ax.axhline(0.4, color='orange', ls='--', lw=1.2, label='Partial (0.4)')
        ax.axvspan(best_pos, best_pos+TRIG_LEN, alpha=0.30, color='limegreen',
                   label=f'Best window (acc={mean_acc:.2f})')
        if designed_pos is not None and designed_pos + TRIG_LEN <= N:
            ax.axvspan(designed_pos, designed_pos+TRIG_LEN, alpha=0.20, color='red',
                       label=f'Phase 4B trigger (acc={designed_acc:.2f})')
        ax.set_xlabel('Position in mRNA (nt)')
        ax.set_ylabel('Unpaired prob')
        ax.set_title(f'{gene} ({role}) — {N} nt | Best: pos={best_pos} acc={mean_acc:.3f} [{verdict}]')
        ax.legend(fontsize=7, loc='upper right')
        ax.grid(alpha=0.25)

    plt.suptitle('Phase 4D — Multi-Target mRNA Accessibility (AI + Literature)\n'
                 '(EHF OR TMC5) AND NOT SRGN — ViennaRNA Base Pair Probability',
                 fontsize=12, fontweight='bold')
    plt.tight_layout()
    plt.savefig(RESULTS_DIR/'p4d_accessibility.png', dpi=150, bbox_inches='tight')
    plt.show(); plt.close()
    print(f'\nPlot saved -> p4d_accessibility.png')

    # Summary table
    print(f'\n{"="*60}')
    print('ACCESSIBILITY SUMMARY')
    print(f'{"="*60}')
    acc_df = pd.DataFrame([r for r in all_acc_results if r.get('verdict') != 'FETCH_FAILED'])
    if len(acc_df):
        print(acc_df[['gene','mean_accessibility','min_accessibility','verdict','best_trigger_pos']].to_string(index=False))
        all_pass = all(r['verdict'] in ('ACCESSIBLE','PARTIAL') for r in all_acc_results if r.get('verdict') != 'FETCH_FAILED')
        if all_pass:
            print('\nAll targets have accessible trigger windows')
        else:
            occluded = [r['gene'] for r in all_acc_results if r.get('verdict') == 'OCCLUDED']
            print(f'\nOccluded targets: {occluded} — consider alternative trigger windows')

    # Save results
    _json.dump(all_acc_results, open(RESULTS_DIR/'p4d_accessibility.json','w'), indent=2)
    acc_df.to_csv(RESULTS_DIR/'p4d_accessibility.csv', index=False)
    print('Results saved -> p4d_accessibility.json / .csv')

except ImportError:
    print('ViennaRNA not available. Install: pip install ViennaRNA')
    print('Accessibility check skipped.')
