"""Recount the six-SNR historical two-factor panel from equality bitmaps.
The paired estimand is class supplied minus absent, or oracle packets minus CRC.
Only the previously archived generation seed is included in this supplement.
"""
import argparse
import hashlib
from itertools import product
import json
from pathlib import Path
import numpy as np
from verify_multiseed import bits, check, compare, label, paired, NAMES, validate

ROOT=Path(__file__).resolve().parent
SNR=(6,6.5,7,7.5,8,9)
D='direct'
C0='receiver_crc_without_cmi'
C1='receiver_crc_with_cmi'
O0='oracle_without_cmi'
O1='oracle_with_cmi'
METHODS=[D,C0,C1,O0,O1]
CONTRASTS=dict(crc_cmi=(C0,C1),oracle_cmi=(O0,O1),mask_with=(C1,O1),mask_without=(C0,O0))
TOL=dict(lpips_normalized=1e-5,psnr_raw=1e-4,clip_clipped=1e-5)


def validate_frame(r):
    paths=r['paths']
    check(set(paths)==set(METHODS) and set(r['diffs'])==set(CONTRASTS),'arms')
    err={x:bits(v['after_bits']) for x,v in paths.items()}
    crc,oracle=[bits(r[k]) for k in ('mask_crc','mask_oracle')]
    before=err[D]
    check(not (before & ~oracle),'oracle missed a true error')
    check(oracle.bit_count()%4==crc.bit_count()%4==0,'packet size')
    check(oracle.bit_count()<=4*before.bit_count(),'spurious oracle packet')
    for arm in METHODS:
        v=paths[arm]
        check(all(np.isfinite(v[k]) for k in NAMES[1:]) and v['lpips_normalized']>=0 and
              abs(v['clip_clipped'])<=1.000001,'scores')
        if arm==D:continue
        m=crc if arm in (C0,C1) else oracle
        check(not ((err[arm]^before)&~m),'unmasked edits')
    masks=dict(crc_cmi=crc,oracle_cmi=oracle,mask_with=crc|oracle,mask_without=crc|oracle)
    changes={}
    for name,(a,b) in CONTRASTS.items():
        diff=bits(r['diffs'][name])
        check(not (diff&~masks[name]) and not ((err[a]^err[b])&~diff) and
              not (diff&~(err[a]|err[b])),'impossible label or mask contrast')
        if name.startswith('mask') and crc==oracle:
            check(diff==0,'equal masks produced different outputs')
        changes[name]=dict(id_changes=diff.bit_count(),fixed=(err[a]&~err[b]).bit_count(),
                           spoiled=(err[b]&~err[a]).bit_count(),both_wrong_changed=(diff&err[a]&err[b]).bit_count())
    # Four observed differences are edges along a closed path through all methods.
    a,b,c,d=(bits(r['diffs'][x]) for x in CONTRASTS)
    check(not ((a&~(b|c|d))|(b&~(a|c|d))|(c&~(a|b|d))|(d&~(a|b|c))),'impossible four-way change')
    return dict(equal_mask=int(oracle==crc),crc_marked=crc.bit_count(),oracle_marked=oracle.bit_count(),
                crc_only=(crc&~oracle).bit_count(),oracle_only=(oracle&~crc).bit_count(),
                crc_missed_errors=(before&~crc).bit_count(),original_errors=before.bit_count()),changes


def summarize(doc,stage80):
    check(doc['stage']==81 and doc['seed']==20261124 and tuple(doc['snr_db'])==SNR,'archive scope')
    grid=set(product(SNR,range(10),range(5)))
    rows={}
    summaries={}
    anchors=validate(stage80,80)
    max_drift=0.
    for r in doc['rows']:
        s,i,t=k=(r['snr_db'],r['image_index'],r['trial'])
        check(k in grid and k not in rows and r['stem']==f'snr{SNR.index(s)}_image{i:02d}_trial{t}','grid')
        rows[k]=r
        summaries[k]=validate_frame(r)
        if s in (6,8):
            ref=anchors[s,i,t,20261124]
            src=stage80['signals'][r['stem']]
            check(r['mask_crc']==src['mask'] and r['paths'][D]['after_bits']==src['before'] and
                  r['paths'][C1]['after_bits']==ref['after_bits'],'archived control fields')
            for arm,name in ((D,'direct'),(C1,'generated')):
                for m in NAMES[1:]:
                    gap=abs(r['paths'][arm][m]-ref[name][m])
                    check(gap<=TOL[m],'archive drift')
                    max_drift=max(gap,max_drift)
    check(set(rows)==grid,'incomplete reception grid')
    out=dict(stage=81,source_stage=62,archived_generation_seed=20261124,images=10,receptions=300,
             generation_outputs=1200,method_scores=1500,matched_stage80_receptions=100,max_abs_drift=max_drift,
             bootstrap='20000 paired resamples of 10 images, seed 7906. All methods and all five trials stay together. Pointwise percentile intervals, no multiple-testing correction.',
             caution='Existing development records. Oracle flags an entire 4-token packet using the transmitted reference. It is not an implementable receiver or an exact token mask. No new generation in this factorial panel.',
             by_snr={})
    draws=np.random.default_rng(7906).integers(0,10,size=(20000,10))
    pairs={}
    for s in SNR:
        group=list(product([s],range(10),range(5)))
        stats=[summaries[k] for k in group]
        def measure(k,arm):
            v=rows[k]['paths'][arm]
            return [bits(v['after_bits']).bit_count()/256]+[v[m] for m in NAMES[1:]]
        images={arm:np.array([measure(k,arm) for k in group]).reshape(10,5,4).mean(axis=1) for arm in METHODS}
        effects={n:images[b]-images[a] for n,(a,b) in CONTRASTS.items()}
        effects.update(interaction=effects['oracle_cmi']-effects['crc_cmi'],
                       crc_unconditional_vs_direct=images[C0]-images[D],
                       crc_supplied_vs_direct=images[C1]-images[D])
        check(np.allclose(effects['interaction'],effects['mask_with']-effects['mask_without'],atol=1e-12,rtol=0),'interaction')
        pairs[s]=effects
        tally={m:sum(x[0][m] for x in stats) for m in stats[0][0]}
        changes={a:{m:sum(x[1][a][m] for x in stats) for m in stats[0][1][a]} for a in CONTRASTS}
        for n,v in changes.items():
            check(v['id_changes']==v['fixed']+v['spoiled']+v['both_wrong_changed'],'aggregate changes')
            check(abs((v['spoiled']-v['fixed'])/(256*50)-effects[n][:,0].mean())<1e-12,'aggregate token balance')
        out['by_snr'][str(s)]=dict(mask_counts=tally,position_counts=changes,
                  means={a:label(d.mean(0)) for a,d in images.items()},
                  effects={a:paired(d,draws) for a,d in effects.items()})
    out['eight_minus_six']={n:paired(pairs[8][n]-pairs[6][n],draws) for n in pairs[6]}
    return out


def verify(folder,write=False):
    def digest(p):return hashlib.sha256(p.read_bytes()).hexdigest()
    a=folder/'stage81_factorial_rows.json'
    b=folder/'stage80_public_rows.json'
    check(digest(a)=='35ccba1c3d508aa7ac0778beb957538189ff5f988e60836357f0cc20edc7b9f3','historical data')
    check(digest(b)=='d54b089f86857eb9259b6b093e11fcac697f2480e2036fe1cdc0823be6656f7f','stage80 data')
    report=summarize(json.loads(a.read_bytes()),json.loads(b.read_bytes()))
    report.update(rows_sha256=digest(a),stage80_sha256=digest(b))
    dst=folder/'stage81_factorial_summary.json'
    if write and not dst.exists():
        dst.write_bytes((json.dumps(report,indent=2,allow_nan=False)+'\n').encode())
    compare(report,json.loads(dst.read_bytes()))
    print('Verified 300 archived receptions, 1500 scores, 1200 factor comparisons and 196 paired estimates')
    for s,b in report['by_snr'].items():
        print(s,'dB matched masks',b['mask_counts']['equal_mask'],'CLIP difference (class supplied - absent)',
              round(b['effects']['crc_cmi']['clip_clipped']['mean'],6))


if __name__=='__main__':
    cli=argparse.ArgumentParser()
    default=ROOT/'evidence' if (ROOT/'evidence').exists() else ROOT.parent.parent.parent/'evidence'
    cli.add_argument('--evidence',type=Path,default=default)
    cli.add_argument('--write',action='store_true')
    args=cli.parse_args()
    verify(args.evidence,args.write)
