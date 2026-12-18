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


def export(stage,trial1=False,*,trial=None):
    base='stage'+str(stage)
    plan=RUN/(base+'_plan.json')
    p=read(plan)
    if trial1:
        check(trial is None,'duplicate trial option')
        trial=1
    tag=base if trial is None else base+'_trial'+str(trial)
    if trial is not None:
        check(stage==81 and type(trial) is int and trial in p['trials'],'subset identity')
        p.update(cases=[c for c in p['cases'] if c['trial']==trial],trials=[trial],expected_cases=60)
    a=read(RUN/(tag+'_token_audit.json'))
    q=read(RUN/(tag+'_score_summary.json'))
    check(a['all_checks_passed'] and q['complete'] and a['plan_sha256']==q['plan_sha256']==sha(plan),'incomplete')
    check(len(p['cases'])==len(a['case_sha256'])==len(q['case_sha256'])==p['expected_cases'],'coverage')
    check(q['stage62_seed_exact_ids']==p['expected_cases']//3,'historical baseline differs')
    rows=[]
    signals={}
    ids={}
    if stage==81:
        check(p['path']=='receiver_crc_without_cmi' and p['class_mode']==0,'unconditional arm')
        parent=read(RUN/'stage80_token_audit.json',p['stage80_audit_sha256'])
        check(parent['all_checks_passed'] and parent['plan_sha256']==p['stage80_plan_sha256'],'parent audit')
        parent_rows=read(RUN/'stage80_public_rows.json',p['stage80_public_sha256'])
        by_key={r['key']:r for r in parent_rows['rows']}
        check(p['cases']==[c for c in read(RUN/'stage80_plan.json',p['stage80_plan_sha256'])['cases']
                           if c['trial'] in p['trials']],'grid')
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
            if stage==81:
                prior=RUN/'stage80_cases'/(k+'.json')
                ref=read(prior,parent['case_sha256'][k])
                check(all(ref[t]==c[t] for t in c) and sha(prior.with_suffix('.npz'))==ref['array_sha256'],k)
                with np.load(prior.with_suffix('.npz'),allow_pickle=False) as old:
                    supplied=old['ids'].reshape(-1).astype('<i4')
                check(hashlib.sha256(supplied.tobytes()).hexdigest()==ref['ids_sha256'] and
                      bitmap(supplied!=tx)==by_key[k]['after_bits'] and out['direct']==by_key[k]['direct'],k)
                out.update(changed_vs_cmi_bits=bitmap(y!=supplied),dropped_steps=r['dropped_steps'],
                           dummy_label=r['dummy_label'],probe_999_exact=r['probe_999_exact'])
            rows.append(out)
    for stem,group in ids.items():
        check(sorted(group)==p['seeds'],stem)
        signals[stem]['changed']={f'{x}_vs_{y}':bitmap(group[x]!=group[y]) for x,y in combinations(sorted(group),2)}
    doc=dict(stage=stage,plan_sha256=sha(plan),seeds=p['seeds'],trials=p['trials'],rows=rows,signals=signals,
             source='Recorded 256-position masks and equality indicators in canonical token order, packed MSB first. Each hexadecimal digit represents four Boolean flags. No image or token values. Quality metrics are from independent local VQGAN decoding. Receiver CRC plus supplied class, equal image weights.')
    if stage==81:
        doc.update(stage80_public_sha256=p['stage80_public_sha256'],
                   source='Receiver CRC, no class, dummy 0. MSB-first bitmaps mark original and residual errors, masks and ID differences between seeds and versus matched stage80 supplied-class outputs. Metrics from independent local VQGAN decoding. No images or raw token values.')
    target=RUN/(tag+'_public_rows.json')
    raw=(json.dumps(doc,separators=(',',':'),allow_nan=False)+'\n').encode()
    if target.exists():check(target.read_bytes()==raw,'output differs')
    else:target.write_bytes(raw)
    print(len(rows),'generations from',len(signals),'distinct receptions',sha(target))


if __name__=='__main__':
    cli=argparse.ArgumentParser()
    cli.add_argument('stage',type=int,choices=(79,80,81))
    group=cli.add_mutually_exclusive_group()
    group.add_argument('--trial1',action='store_true',help='Stage81 second saved reception')
    group.add_argument('--trial',type=int,choices=range(5),help='Stage81 single reception index')
    opts=cli.parse_args()
    export(opts.stage,opts.trial1,trial=opts.trial)
