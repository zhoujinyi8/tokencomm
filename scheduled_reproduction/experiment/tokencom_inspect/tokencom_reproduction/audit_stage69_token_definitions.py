"""Recount demo recovery, residual mismatches and net repairs from stored token arrays."""
from collections import Counter
from pathlib import Path
import hashlib
import json
import numpy as np

ROOT = Path(__file__).resolve().parent
RUN = ROOT / 'runs'
STUDIES = [('fixed', 'stage54_development', 'stage54_development_phy'),
           ('random', 'stage60_randomized', 'stage60_randomized_phy'),
           ('padded', 'stage62_matched', 'stage61_matched_padded_inputs')]
SNRS = [6, 6.5, 7, 7.5, 8, 9]
QUALITY = ['psnr_raw', 'lpips_normalized', 'clip_clipped']


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def count(tx, rx, mask, final):
    if not (tx.shape == rx.shape == mask.shape == final.shape == (256,)):
        raise ValueError('Unexpected number of token positions')
    if mask.dtype != bool or np.any(final[~mask] != rx[~mask]):
        raise ValueError('Invalid mask or edited unmasked position')
    before = rx != tx
    after = final != tx
    n = lambda x: int(np.count_nonzero(x))
    row = dict(tokens=tx.size, masked=n(mask), masked_correct=n(mask & ~after),
               unmasked_errors=n(~mask & after), before=n(before), after=n(after),
               repaired=n(before & ~after), spoiled=n(~before & after))
    assert row['after'] == row['masked'] - row['masked_correct'] + row['unmasked_errors']
    assert row['after'] == row['before'] - row['repaired'] + row['spoiled']
    return row


def cohort(label, prefix, physical, sent):
    ledger = RUN / (prefix + '_recovery_progress.json')
    progress = json.loads(ledger.read_bytes())
    if len(progress['case_sha256']) != 300:
        raise ValueError('Incomplete cohort')
    rows = []
    for s, snr in enumerate(SNRS):
        for i in range(10):
            for t in range(5):
                key = f'snr{s}_image{i:02d}_trial{t}'
                path = RUN / (prefix + '_recovery') / (key + '.json')
                data = json.loads(path.read_bytes())
                assert digest(path) == progress['case_sha256'][path.name]
                assert [data[k] for k in ['snr_db', 'image_index', 'trial']] == [snr, i, t]
                phy = RUN / physical / (key + '.npz')
                latent = path.with_suffix('.npz')
                assert digest(phy) == data['source_phy_sha256'] and digest(latent) == data['latent_sha256']
                stats = {v['path']: v for v in data['rows']}
                with np.load(phy) as p, np.load(latent) as z:
                    tx = sent[i].reshape(-1)
                    rx = p['received'].reshape(-1)
                    assert np.array_equal(z['direct'].reshape(-1), rx)
                    assert np.array_equal(z['ideal_correct_tokens'].reshape(-1), tx)
                    for kind in (['oracle', 'receiver_crc'] if label=='padded' else ['oracle']):
                        mask = p['crc_token_mask' if kind=='receiver_crc' else 'oracle_token_mask'].astype(bool).reshape(-1)
                        for mode in ('with_cmi', 'without_cmi'):
                            name = kind + '_' + mode if label=='padded' else mode
                            c = count(tx, rx, mask, z[name].reshape(-1))
                            assert c['after'] == 256 - stats[name]['correct_tokens']
                            assert c['before'] == 256 - stats['direct']['correct_tokens']
                            rows.append(dict(study=label, snr=snr, image=i, trial=t, mask=kind, mode=mode,
                                             **c, **{k:stats[name][k]-stats['direct'][k] for k in QUALITY}))
    return rows, digest(ledger)


def summarize(rows, draws):
    assert len(rows)==50 and len({(v['image'], v['trial']) for v in rows})==50
    totals = {k:sum(v[k] for v in rows) for k in ('tokens', 'masked', 'masked_correct', 'unmasked_errors',
                                                  'before', 'after', 'repaired', 'spoiled')}
    n = totals['tokens']
    result = dict(counts=totals, author_ter_af=totals['masked_correct']/n,
                  masked_accuracy=totals['masked_correct']/totals['masked'] if totals['masked'] else None,
                  residual_ter=totals['after']/n, direct_ter=totals['before']/n,
                  net_repaired_fraction=(totals['repaired']-totals['spoiled'])/n)
    for key in QUALITY:
        paired = np.array([np.mean([v[key] for v in rows if v['image']==i]) for i in range(10)])
        assert np.isfinite(paired).all()
        result[key+'_delta'] = dict(mean=float(paired.mean()), ci95=np.quantile(paired[draws].mean(axis=1), [.025,.975]).tolist(),
                                    improved_images=int(np.sum(paired<0 if key=='lpips_normalized' else paired>0)))
    return result


def main():
    source = RUN/'stage26_official_token_link_snr8_5trials.npz'
    with np.load(source) as link:
        sent = link['transmitted'].copy()
    draws = np.random.default_rng(6901).integers(0,10,size=(20000,10))
    ledgers, summaries, all_rows = {}, [], []
    for label, prefix, physical in STUDIES:
        rows, ledgers[label] = cohort(label, prefix, physical, sent)
        all_rows.extend(rows)
        for snr,kind,mode in sorted({(v['snr'],v['mask'],v['mode']) for v in rows}):
            group = [v for v in rows if (v['snr'],v['mask'],v['mode'])==(snr,kind,mode)]
            summaries.append(dict(study=label,snr=snr,mask=kind,mode=mode,**summarize(group,draws)))
        print(label, len(rows), flush=True)
    assert len(summaries)==48 and len(all_rows)==2400
    path = RUN/'stage69_token_rows.json'
    path.write_text(json.dumps(all_rows,sort_keys=True),encoding='utf-8')
    result = dict(source_sha256=digest(Path(__file__)),source_token_sha256=digest(source),ledger_sha256=ledgers,
                  source_receptions=900,generated_paths=2400,positions_compared=2400*256,
                  author_clarification='https://github.com/liqiao19/TokenCom_Code/issues/1#issuecomment-7255616211',
                  rows_sha256=digest(path),groups=summaries,
                  scope='Post hoc recount on the same 10 development images, 5 trials each. No new inference. Quality differences use stored metrics, generated minus direct. Pointwise percentile intervals resample images with trials together, 20000 draws, seed 6901. No multiple-comparison adjustment.',
                  paper_baseline_ready=False)
    (RUN/'stage69_token_audit.json').write_text(json.dumps(result,indent=2),encoding='utf-8')
    for row in summaries:
        if row['snr']==6 and row['mode']=='with_cmi':
            print(row)


if __name__ == '__main__':
    main()
