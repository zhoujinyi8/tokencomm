"""Export anonymous equality indicators and image metrics after both independent audits."""
from pathlib import Path
import argparse
import hashlib
from itertools import combinations
import json

import numpy as np

ROOT=Path(__file__).resolve().parent
RUN=ROOT/'runs'
METRICS=['psnr_raw','lpips_normalized','clip_clipped']


def check(x,label):
    if not x:
        raise ValueError(label)


def read(p,h=None):
    raw=p.read_bytes()
    if h:
        check(hashlib.sha256(raw).hexdigest()==h,p)
    return json.loads(raw)


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def bitmap(mask):
    return np.packbits(mask.reshape(256),bitorder='big').tobytes().hex()


def export(stage):
    base='stage'+str(stage)
    plan=RUN/(base+'_plan.json')
    p=read(plan)
    a=read(RUN/(base+'_token_audit.json'))
    q=read(RUN/(base+'_score_summary.json'))
    check(a['all_checks_passed'] and q['complete'] and a['plan_sha256']==q['plan_sha256']==sha(plan),'incomplete')
    check(len(p['cases'])==len(a['case_sha256'])==len(q['case_sha256'])==p['expected_cases'],'coverage')
    check(q['stage62_seed_exact_ids']==p['expected_cases']//3,'historical baseline differs')
    rows=[]
    signals={}
    ids={}
    for c in p['cases']:
        k,stem=c['key'],c['stem']
        receipt=RUN/(base+'_cases')/(k+'.json')
        r=read(receipt,a['case_sha256'][k])
        score=read(RUN/(base+'_scores')/(k+'.json'),q['case_sha256'][k+'.json'])
        check(r['plan_sha256']==score['plan_sha256']==sha(plan) and score['ids_sha256']==r['ids_sha256'],k)
        check(score['generation_receipt_sha256']==sha(receipt) and all(r[t]==c[t] for t in c),k)
        latent=receipt.with_suffix('.npz')
        channel=RUN/'stage61_matched_padded_inputs'/(stem+'.npz')
        check(sha(latent)==r['array_sha256'] and sha(channel)==c['phy_sha256'],k)
        with np.load(latent,allow_pickle=False) as d,np.load(channel,allow_pickle=False) as source:
            y=d['ids'].reshape(-1).astype('<i4')
            tx=source['transmitted'].reshape(-1)
            rx=source['received'].reshape(-1)
            mask=source['crc_token_mask'].reshape(-1).astype(bool)
            check(hashlib.sha256(y.tobytes()).hexdigest()==r['ids_sha256'] and np.array_equal(rx[~mask],y[~mask]),k)
            direct=dict(mask=bitmap(mask),before=bitmap(rx!=tx))
            check(signals.setdefault(stem,direct)['before']==direct['before'] and signals[stem]['mask']==direct['mask'],k)
            ids.setdefault(stem,{})[c['seed']]=y
            out={name:r[name] for name in ['key','image_index','snr_db','trial','seed','masked','before','after','masked_correct',
                                          'repaired','spoiled','ter_af','unmasked_errors','steps','changed_vs_historical']}
            out.update(after_bits=bitmap(y!=tx))
            for kind in ('direct','generated'):
                out[kind]={m:score[kind][m] for m in METRICS}
            rows.append(out)
    for stem,group in ids.items():
        check(sorted(group)==p['seeds'],stem)
        signals[stem]['changed']={f'{x}_vs_{y}':bitmap(group[x]!=group[y]) for x,y in combinations(sorted(group),2)}
    doc=dict(stage=stage,plan_sha256=sha(plan),seeds=p['seeds'],trials=p['trials'],rows=rows,signals=signals,
             source='Recorded 256-position masks and equality indicators in canonical token order, packed MSB first. Each hexadecimal digit represents four Boolean flags. No image or token values. Quality metrics are from independent local VQGAN decoding. Receiver CRC plus supplied class, equal image weights.')
    target=RUN/(base+'_public_rows.json')
    raw=(json.dumps(doc,separators=(',',':'),allow_nan=False)+'\n').encode()
    if target.exists():check(target.read_bytes()==raw,'output differs')
    else:target.write_bytes(raw)
    print(len(rows),'generations from',len(signals),'distinct receptions',sha(target))


if __name__=='__main__':
    cli=argparse.ArgumentParser()
    cli.add_argument('stage',type=int,choices=(79,80))
    export(cli.parse_args().stage)
