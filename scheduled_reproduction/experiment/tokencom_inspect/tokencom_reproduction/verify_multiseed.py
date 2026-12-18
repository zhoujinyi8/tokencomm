"""No model or private data needed. Recount all token flags and reproduce paired cluster statistics."""
import argparse
import hashlib
from itertools import combinations,product
import json
from pathlib import Path
import numpy as np

ROOT=Path(__file__).resolve().parent
SEEDS=[20261124,20261125,20261126]
SNRS=[6,8]
NAMES=['residual_ter','psnr_raw','lpips_normalized','clip_clipped']
TRIALS={79:[1],80:[0,1,2,3,4],81:[0,1,2,3,4]}
MASK=(1<<256)-1


def check(cond,msg):
    if not cond:raise ValueError(msg)


def bits(s):
    check(isinstance(s,str) and len(s)==64 and set(s)<=set('0123456789abcdef'),'invalid 256-bit string')
    return int(s,16)


def stem(s,i,t):
    return f'snr{0 if s==6 else 4}_image{i:02d}_trial{t}'


def validate(doc,stage,trials=None):
    if trials is None:trials=TRIALS[stage]
    check(doc['stage']==stage and doc['trials']==trials and doc['seeds']==SEEDS,'protocol')
    grid=set(product(SNRS,range(10),trials,SEEDS))
    rows={}
    for r in doc['rows']:
        k=tuple(r[x] for x in ('snr_db','image_index','trial','seed'))
        check(k in grid and k not in rows,'missing or duplicate case')
        rows[k]=r
    check(set(rows)==grid and len(doc['signals'])==len(rows)//3,'incomplete panel')
    for s,i,t in product(SNRS,range(10),trials):
        st=stem(s,i,t)
        f=doc['signals'][st]
        mask=bits(f['mask'])
        before=bits(f['before'])
        ref=rows[s,i,t,SEEDS[0]]
        check(mask!=0 and ref['changed_vs_historical']==0,st)
        errs={}
        for z in SEEDS:
            r=rows[s,i,t,z]
            check(r['key']==st+'_seed'+str(z) and r['direct']==ref['direct'],st)
            err=errs[z]=bits(r['after_bits'])
            check(not ((before^err)&~mask),'unmasked change')
            counts=dict(before=before,after=err,masked=mask,masked_correct=mask&~err,
                        repaired=before&~err,spoiled=err&~before,unmasked_errors=err&~mask)
            check(all(r[name]==b.bit_count() for name,b in counts.items()),'token recount')
            check(r['ter_af']==r['masked_correct']/256 and r['after']==r['before']-r['repaired']+r['spoiled'],'definitions')
            for name in ('direct','generated'):
                v=r[name]
                check(all(np.isfinite(v[m]) for m in NAMES[1:]) and v['lpips_normalized']>=0 and
                      abs(v['clip_clipped'])<=1.000001,'non-finite or invalid score')
        changed={}
        for x,y in combinations(SEEDS,2):
            diff=bits(f['changed'][f'{x}_vs_{y}'])
            check(not (diff&~mask) and not ((errs[x]^errs[y])&~diff) and not (diff&~(errs[x]|errs[y])),
                  'impossible pairwise ID changes')
            if x==SEEDS[0]:check(diff.bit_count()==rows[s,i,t,y]['changed_vs_historical'],'historical disagreement')
            changed[x,y]=diff
        u,v,w=changed.values()
        check(not ((u&~(v|w))|(v&~(u|w))|(w&~(u|v))),'inconsistent three-way equality')
    return rows


def values(r,kind):
    return [r['before' if kind=='direct' else 'after']/256]+[r[kind][m] for m in NAMES[1:]]


def label(a):
    return dict(zip(NAMES,np.asarray(a).tolist()))


def paired(delta,draws):
    check(delta.shape==(10,4),'ten image clusters')
    q=np.quantile(delta[draws].mean(axis=1),[.025,.975],axis=0)
    return {key:dict(mean=float(delta[:,j].mean()),ci95=q[:,j].tolist(),
                     better_images=int(((1 if j in [1,3] else -1)*delta[:,j]>0).sum()),
                     by_image=delta[:,j].tolist()) for j,key in enumerate(NAMES)}


def variation(y):
    # y is image x trial x seed x endpoint. Equal weights, population divisors.
    grouped=y.mean(axis=2)
    seed_within=((y-grouped[:,:,None,:])**2).mean(axis=(0,1,2))
    trials_within=grouped.var(axis=1).mean(axis=0)
    total=y.var(axis=(1,2)).mean(axis=0)
    check(np.allclose(seed_within+trials_within,total,rtol=0,atol=1e-11),'variance decomposition')
    return dict(mean_seed_range=label(np.ptp(y,axis=2).mean(axis=(0,1))),
                rms_seed_within_reception=label(np.sqrt(seed_within)),
                rms_trial_of_seed_means=label(np.sqrt(trials_within)) if y.shape[1]>1 else None)


def summarize(doc,stage,trials=None):
    if trials is None:trials=TRIALS[stage]
    rows=validate(doc,stage,trials)
    draws=np.random.default_rng(7906).integers(0,10,size=(20000,10))
    report=dict(stage=stage,images=10,physical_receptions=20*len(trials),generations=len(rows),
                generation_seeds=SEEDS,trials=trials,by_snr={},
                convention='Original 10 development images, one per class. Mean over seeds and trials within each image, then over equally weighted images. Percentile 95% pointwise bootstrap resamples paired images, preserving all trials and seeds (20000 draws, seed 7906). No multiplicity correction. Descriptive, not generalization to ImageNet100.',
                variation_definition='RMS within-reception generation variation includes seed interactions. Trial RMS uses trial-specific means over three seeds, centered within each image. Both use population denominators for the observed grid.',
                limits='Fixed generation seeds. Receiver CRC with supplied class. No receiver side information cost or independent holdout test. Trial indices paired across SNR do not imply identical noise.')
    if stage==81:
        report['limits']='No class provided. Receiver CRC with fixed seeds. Development images only. Trial identifiers match across SNR but noise need not.'
    means={}
    for s in SNRS:
        group=[rows[s,i,t,z] for i,t,z in product(range(10),trials,SEEDS)]
        d,y=[np.array([values(r,k) for r in group]).reshape(10,len(trials),3,4) for k in ('direct','generated')]
        di,yi=d.mean((1,2)),y.mean((1,2))
        means[s]=di,yi
        counts={m:sum(r[m] for r in group) for m in ['before','after','masked','masked_correct','unmasked_errors','repaired','spoiled']}
        comparisons={}
        for x,z in combinations(SEEDS,2):
            key=f'{x}_vs_{z}'
            changed=[]
            correctness=[]
            for i,t in product(range(10),trials):
                flags=doc['signals'][stem(s,i,t)]
                changed.append(bits(flags['changed'][key]).bit_count())
                correctness.append((bits(rows[s,i,t,x]['after_bits'])^bits(rows[s,i,t,z]['after_bits'])).bit_count())
            comparisons[key]=dict(changed_ids=sum(changed),mean_changed_ids=float(np.mean(changed)),
                                  changed_receptions=sum(v>0 for v in changed),changed_correctness=sum(correctness),
                                  different_but_both_wrong=sum(changed)-sum(correctness),
                                  changed_mask_fraction=sum(changed)/(counts['masked']//3))
        shifts=sum(v['changed_ids'] for v in comparisons.values())
        report['by_snr'][str(s)]=dict(snr_db=s,frames=len(group)//3,generated_rows=len(group),
                  direct=label(di.mean(0)),generated=label(yi.mean(0)),
                  seed_means={str(z):label(y[:,:,j,:].mean((0,1))) for j,z in enumerate(SEEDS)},
                  paired_generated_minus_direct=paired(yi-di,draws),counts_repeated_per_seed=counts,
                  masked_hit_fraction=counts['masked_correct']/(len(group)*256),
                  pairwise_mean_changed_ids=shifts/len(group),pairwise_changed_mask_fraction=shifts/counts['masked'],
                  seed_pairs=comparisons,variation=variation(y))
    d6,y6=means[6]
    d8,y8=means[8]
    report['paired_8_minus_6']=dict(direct=paired(d8-d6,draws),generated=paired(y8-y6,draws),
                                  change_in_generation_effect=paired((y8-d8)-(y6-d6),draws))
    return report


def compare(a,b):
    if isinstance(a,dict):
        check(a.keys()==b.keys(),'reported fields differ')
        for k in a:compare(a[k],b[k])
    elif isinstance(a,list):
        check(len(a)==len(b),'length')
        for x,y in zip(a,b):compare(x,y)
    elif isinstance(a,float):
        check(np.isclose(a,b,atol=1e-10,rtol=0),'summary differs')
    else:check(a==b,'summary differs')


def verify(stage,folder,write=False):
    name=f'stage{stage}'
    path=folder/(name+'_public_rows.json')
    doc=json.loads(path.read_bytes())
    plan=folder/(name+'_plan.json')
    check(doc['plan_sha256']==hashlib.sha256(plan.read_bytes()).hexdigest(),'plan')
    p=json.loads(plan.read_bytes())
    check(p['expected_cases']==len(doc['rows']) and p['path']=='receiver_crc_with_cmi' and
          {v['key'] for v in p['cases']}=={v['key'] for v in doc['rows']},'plan coordinates')
    result=summarize(doc,stage)
    if stage==80:
        first=json.loads((folder/'stage79_public_rows.json').read_bytes())
        prev=validate(first,79)
        now=validate(doc,80)
        check(all(prev[k]==now[k] for k in prev) and
              all(doc['signals'][k]==v for k,v in first['signals'].items()),'subset changed')
        result['unchanged_stage79_rows']=len(prev)
    result['public_rows_sha256']=hashlib.sha256(path.read_bytes()).hexdigest()
    out=folder/(name+'_paired_summary.json')
    if write and not out.exists():
        out.write_bytes((json.dumps(result,indent=2,allow_nan=False)+'\n').encode())
    compare(result,json.loads(out.read_bytes()))
    print('Verified',stage,len(doc['rows']),'generations',len(doc['signals']),'receptions, counts, pairs and bootstrap')
    for label_s,r in result['by_snr'].items():
        print(label_s,'dB',r['generated'],'changed IDs',r['pairwise_mean_changed_ids'])


if __name__=='__main__':
    cli=argparse.ArgumentParser()
    cli.add_argument('stage',type=int,choices=(79,80))
    # A standalone archive may be unpacked close to a drive root.
    default_evidence=ROOT/'evidence'
    if not default_evidence.is_dir() and len(ROOT.parents)>=3:
        default_evidence=ROOT.parents[2]/'evidence'
    cli.add_argument('--evidence',type=Path,default=default_evidence)
    cli.add_argument('--write',action='store_true')
    args=cli.parse_args()
    verify(args.stage,args.evidence,args.write)
