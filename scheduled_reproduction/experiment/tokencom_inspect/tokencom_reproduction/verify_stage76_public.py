"""Public replay of the controlled CRC probe and the two pairs of receiver runs.

Only equality indicators are exported, never the original, received, or generated IDs.
The indicators support recounting and cannot establish the truth of neural predictions.
"""
import argparse
import hashlib
import json
import re
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent
RUN = ROOT/'runs'
NAME = 'stage76_position_indicators.json'
ARMS = ['original','shifted_reference','next_seed']


def check(ok,why):
    if not ok:
        raise ValueError(why)


def read(path):
    return json.loads(path.read_bytes())


def export():
    import numpy as np
    plan = read(RUN/'stage76_replay_plan.json')
    primary = RUN/'stage76_probe_ids.npz'
    source = RUN/'stage61_matched_padded_inputs'/(plan['key']+'.npz')
    check(hashlib.sha256(source.read_bytes()).hexdigest()==plan['input_hashes'][source.relative_to(RUN).as_posix()],'source')
    def bits(v):
        return ''.join('1' if x else '0' for x in v.reshape(256))
    with np.load(primary) as f, np.load(source) as rx:
        tx = rx['transmitted'].reshape(256).astype('int64')
        obj = dict(stage=76, description='Bit strings in the saved 256-position order. A 1 indicates membership in the named set.',
                   crc_mask=bits(rx['crc_token_mask']),wrong_before=bits(rx['received'].reshape(256)!=tx),
                   changed_with_reference=bits(f['original']!=f['shifted_reference']),
                   changed_with_seed=bits(f['original']!=f['next_seed']),arms={})
        for i,arm in enumerate(ARMS):
            check(plan['conditions'][i]['name']==arm,'arm')
            ref=(tx+plan['conditions'][i]['offset'])%1024
            obj['arms'][arm]=dict(wrong_after=bits(f[arm]!=tx),equals_supplied_reference=bits(f[arm]==ref))
    path=RUN/NAME
    data=(json.dumps(obj,indent=2)+'\n').encode()
    if path.exists():
        check(path.read_bytes()==data,'changed export')
    else:
        path.write_bytes(data)


def positions(s):
    check(re.fullmatch('[01]{256}',s),'bad position flags')
    return {i for i,x in enumerate(s) if x=='1'}


def verify_probe(folder):
    summary=read(folder/'stage76_replay_summary.json')
    plan=folder/'stage76_replay_plan.json'
    check(hashlib.sha256(plan.read_bytes()).hexdigest()==summary['plan_sha256'],'plan identity')
    flags=read(folder/NAME)
    check([row['name'] for row in summary['rows']]==ARMS and set(flags['arms'])==set(ARMS),'missing arm')
    mask=positions(flags['crc_mask'])
    before=positions(flags['wrong_before'])
    check(len(mask)==136 and len(before)==33 and before<=mask,'fixed CRC example')
    afters=[]
    for row in summary['rows']:
        name=row['name']
        item=flags['arms'][name]
        after=positions(item['wrong_after'])
        afters.append(after)
        same=positions(item['equals_supplied_reference'])
        check((after^before)<=mask and len(mask)==row['masked_positions'],'unmasked edit or denominator')
        if name!='shifted_reference':
            check(same==set(range(256))-after,'actual reference equality')
        else:
            check(same<=after,'shifted reference cannot match a true ID')
        hits=len(same&mask)
        check(hits/256==row['reference_ter_af'] and hits==row['correct_masked_against_supplied_reference'],'TER_af')
        check(len(mask-after)==row['correct_masked_against_true_ids'] and len(after)==row['residual_wrong_against_true_ids'],'mismatch count')
        print(name,dict(repaired=len(before-after),spoiled=len(after-before),residual_errors=len(after),
                        masked_reference_matches=hits))
    for i,field in [(1,'changed_with_reference'),(2,'changed_with_seed')]:
        changed=positions(flags[field])
        check((afters[0]^afters[i])<=changed<=mask,'inconsistent paired differences')
        check(changed<=afters[0]|afters[i],'two correct predictions must agree')
        if i==1:
            check((not changed)==summary['shifted_reference_same_ids'],'intervention')
        else:
            check(len(changed)==summary['seed_changed_ids'],'seed')
    px=read(folder/'stage76_pixel_verification.json')
    check(len(px['scores'])==3 and px['all_three_exact'],'fresh decoder')
    for score,row in zip(px['scores'],summary['rows']):
        check(score['condition']==row['name'] and score['pixel_sha256']==row['pixel_sha256'] and
              abs(score['psnr_db']-row['psnr_raw'])<1e-10,'independent decoder differs')


def verify_receivers(folder):
    data=read(folder/'stage71_bounded_comparison.json')
    rows=data['native_rows']
    check(len(rows)==len({r['case_index'] for r in rows})==52 and sum(r['byte_exact'] for r in rows)==2,'receiver coordinates')
    for tag,left,right in [('original_replay','old1','old2'),('bounded_replay','pass1','pass2')]:
        transitions=Counter()
        for row in rows:
            a,b=row[left],row[right]
            if a['outcome']!=b['outcome']:
                state='status_changed'
            elif a['outcome'] in ('decoded_finite','clean_reference'):
                check(all(re.fullmatch('[0-9a-f]{64}',x['pixel_sha256']) for x in [a,b]),'pixel hash')
                state='pixels_exact' if a['pixel_sha256']==b['pixel_sha256'] else 'pixels_changed'
            else:
                state='same_erasure'
            check(state==row[tag],'receiver classification')
            if row['byte_exact']:
                check(state=='pixels_exact','positive control')
            else:
                transitions[state]+=1
        check(transitions==Counter(data[tag]['outcomes']),tag)
        print(tag,dict(transitions))


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--export',action='store_true')
    p.add_argument('--probe-only',action='store_true')
    p.add_argument('--evidence',type=Path,default=ROOT.parents[2]/'evidence')
    args=p.parse_args()
    if args.export:
        export()
        args.evidence=RUN
    verify_probe(args.evidence)
    if not args.probe_only:
        verify_receivers(args.evidence)
