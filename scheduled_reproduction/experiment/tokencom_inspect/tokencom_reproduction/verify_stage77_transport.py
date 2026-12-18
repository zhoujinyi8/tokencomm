"""Public recount of coverage, forward cost, receiver output, and paired perceptual scores."""
import argparse
from collections import Counter
from hashlib import sha256
from itertools import combinations
import json
import math
from pathlib import Path
from statistics import fmean

ROOT = Path(__file__).resolve().parent
RUN = ROOT/'runs'
POLICIES = ('header','header_z','header_front')
SNRS = (6.,6.5,7.,7.5,8.,9.)
NAMES = ('psnr_db','lpips_normalized','clip_clipped')


def read(path):
    return json.loads(path.read_bytes())


def check(cond, why):
    if not cond:
        raise ValueError(why)


def equal(a,b):
    if a is None or b is None:
        check(a is None and b is None,'missing value')
    else:
        check(math.isclose(a,b,abs_tol=1e-9,rel_tol=0),f'{a} vs {b}')


def save(path,obj):
    raw = (json.dumps(obj,ensure_ascii=True,separators=(',',':'),allow_nan=False)+'\n').encode()
    if path.exists():
        check(path.read_bytes()==raw,'existing output differs')
    else:
        path.write_bytes(raw)


def pack():
    details=RUN/'stage72_policy_details.json'
    expected=read(RUN/'stage72_policy_audit.json')['detail_sha256']
    check(sha256(details.read_bytes()).hexdigest()==expected,'manifest')
    rows=read(details)['policies']
    inputs=sorted({r['received_sha256'] for p in POLICIES for r in rows[p]})
    coords=[]
    for i in range(300):
        key=lambda v:[v[k] for k in ('case_index','snr_db','image_index','trial')]
        case=key(rows['header'][i])
        records=[]
        for p in POLICIES:
            r=rows[p][i]
            check(case==key(r) and case[0]==i,'coordinate mismatch')
            records.append([inputs.index(r['received_sha256']),r['outcome'],int(r['byte_exact']),
                            r['forward_qam_symbols'],r['logical_feedback_events']])
        coords.append(case+records)
    save(RUN/'stage77_coordinates.json',dict(detail_sha256=expected,
         columns='case_index, SNR_dB, image, trial, header, header_z, header_front',
         policy_columns='input_index, outcome, byte_exact, forward_QAM_symbols, logical_feedback_events',
         input_sha256=inputs,rows=coords))


def mean(x):
    return fmean(x) if x else None


def verify(folder):
    meta=read(folder/'stage77_coordinates.json')
    ids=meta['input_sha256']
    raw=folder/'stage72_policy_audit.json'
    audit=read(raw)
    quality=read(folder/'stage74_perceptual.json')
    check(quality['complete'] and audit['integrity_passed'],'incomplete audit')
    check(sha256(raw.read_bytes()).hexdigest()==quality['stage72_audit_sha256'],'score provenance')
    check(quality['stage72_details_sha256']==meta['detail_sha256']==audit['detail_sha256'],'different receipts')
    check(len(set(ids))==len(ids)==596 and len(meta['rows'])==300,'unexpected coverage')
    idx={(r['received_sha256'],r['image_index']):r for r in quality['scores']}
    check(len(idx)==len(quality['scores'])==quality['offline_scored_pairs'],'duplicates')
    seen=set()
    values={p:[] for p in POLICIES}
    cache={}
    used=set()
    for i,row in enumerate(meta['rows']):
        n,snr,img,trial,*records=row
        check(n==i and len(records)==3,'order')
        seen.add((snr,img,trial))
        for p,(j,code,exact,cost,fb) in zip(POLICIES,records):
            check(0<=j<596 and cost>0 and cost%26==0 and fb>=0,'transport accounting')
            check(cache.setdefault(j,code)==code,'same input, different outcome')
            key=ids[j],img
            score=idx.get(key)
            check((code=='decoded_finite')==(score is not None),'score coverage')
            if score is not None:
                used.add(key)
                check(all(math.isfinite(score[m]) for m in NAMES),'score')
            check(exact in (0,1) and (not exact or score is not None),'exact control')
            values[p].append((snr,j,code,cost,fb,exact,score))
    check(used==set(idx) and len(cache)==596,'unseen record')
    check(seen=={(s,i,t) for s in SNRS for i in range(10) for t in range(5)},'missing group')
    check(Counter(cache.values())==Counter(audit['unique_outcomes']),'unique outcomes')
    for p in POLICIES:
        for group in [None,*SNRS]:
            a=audit['per_policy'][p]
            q=quality['per_policy'][p]
            if group is not None:
                a=a['per_snr'][str(group)]
                q=q['per_snr'][str(group)]
            records=[r for r in values[p] if group is None or group==r[0]]
            finite=[r[-1] for r in records if r[-1] is not None]
            check(len(finite)==a['decoded']==q['decoded'] and len(records)-len(finite)==a['erasures']==q['erasures'],'totals')
            check(sum(r[5] for r in records)==a['byte_exact'],'unchanged byte count')
            equal(fmean(r[3] for r in records),a['mean_forward_qam_symbols'])
            equal(fmean(r[4] for r in records),a['mean_logical_feedback_events'])
            for metric in NAMES:
                v=mean([s[metric] for s in finite])
                if metric=='psnr_db':
                    target=a.get('conditional_mean_psnr_db',a.get('mean_psnr_db'))
                else:
                    target=q['conditional_mean'][metric]
                equal(v,target)
    pairs={}
    for left,right in combinations(POLICIES,2):
        pairs_key=f'{right}_minus_{left}'
        for group in [None,*SNRS]:
            records=[(a,b) for a,b in zip(values[left],values[right]) if group is None or a[0]==group]
            common=[(a,b) for a,b in records if a[-1] and b[-1]]
            changed=[(a,b) for a,b in common if a[1]!=b[1]]
            delta=lambda pairs:{m:mean([b[-1][m]-a[-1][m] for a,b in pairs]) for m in NAMES}
            result=dict(common=len(common),changed_common=len(changed),
                        left_only=sum(bool(a[-1]) and not b[-1] for a,b in records),
                        right_only=sum(bool(b[-1]) and not a[-1] for a,b in records),
                        neither=sum(not a[-1] and not b[-1] for a,b in records),
                        mean_forward_delta=fmean(b[3]-a[3] for a,b in records),delta=delta(common),changed_delta=delta(changed))
            if group is None:
                pairs[pairs_key]=result
            else:
                q=quality['paired_deltas'][pairs_key][str(group)]
                check(len(common)==q['jointly_finite'] and len(changed)==q['changed_jointly_finite'],'common support')
                for m in NAMES[1:]:
                    equal(result['delta'][m],q['mean_delta'][m])
                    equal(result['changed_delta'][m],q['changed_input_mean_delta'][m])
    source,target=values['header'],values['header_z']
    gains=[sum(int(b[-1] is not None)-int(a[-1] is not None)
               for a,b,row in zip(source,target,meta['rows']) if row[2]==i) for i in range(10)]
    check(gains==[5,13,2,11,5,10,2,1,8,10],'per-image gain')
    for retained,expected in [(True,[13.8235,.64216,.53573]),(False,[11.2845,.71201,.51369])]:
        subset=[b[-1] for a,b in zip(source,target) if b[-1] and bool(a[-1])==retained]
        for k,m in enumerate(NAMES):
            digits=4 if k==0 else 5
            check(round(fmean(x[m] for x in subset),digits)==expected[k],'published subgroup quality')
    return dict(stage=77,policy_frames=900,unique_inputs=len(ids),unique_scores=len(idx),complete=True,pairs=pairs,
                interpretation='Right minus left. Conditional on jointly finite outputs. Equal input reuse is not replication. Costs exclude feedback airtime.')


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--export',action='store_true')
    parser.add_argument('--evidence',type=Path,default=ROOT.parents[2]/'evidence')
    args=parser.parse_args()
    if args.export:
        pack()
        args.evidence=RUN
    output=verify(args.evidence)
    path=args.evidence/'stage77_transport_summary.json'
    if args.export:
        save(path,output)
    else:
        stored=read(path)
        for tag,v in output['pairs'].items():
            for key,value in v.items():
                ref=stored['pairs'][tag][key]
                if isinstance(value,dict):
                    for metric,x in value.items():
                        equal(x,ref[metric])
                else:
                    equal(value,ref)
    print('Verified 900 policy coordinates, 596 distinct inputs, all conditional scores and all paired deltas')
