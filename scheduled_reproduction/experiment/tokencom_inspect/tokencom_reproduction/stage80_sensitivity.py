"""Read-only leave-one-group-out sensitivity for stage 80 (or 79).

Run with Python and optional --stage 79. Reads the public rows and paired
summary locally or from the snapshot. No image, inference library or raw ID is needed.
"""
from argparse import ArgumentParser
from hashlib import sha256
from itertools import combinations, product
import json
from math import fsum, isfinite
from pathlib import Path
import re


HERE = Path(__file__).resolve().parent
if not (HERE/'stage79_public_rows.json').exists():
    HERE = HERE.parents[2]/'evidence'
METRICS = ('residual_ter','psnr_raw','lpips_normalized','clip_clipped')
SEEDS = (20261124,20261125,20261126)
SNR = {6:0,8:4}
IMAGES = tuple(range(10))


def check(ok, msg):
    if not ok:
        raise ValueError(msg)


def avg(values):
    values = tuple(values)
    check(values and all(map(isfinite,values)), 'Empty or nonfinite subset')
    return fsum(values)/len(values)


def bits(raw):
    check(re.fullmatch('[0-9a-fA-F]{64}', raw),'Expected 256 position flags')
    return int(raw,16)


def load(stage):
    raw = (HERE/f'stage{stage}_public_rows.json').read_bytes()
    public = json.loads(raw)
    ref = json.loads((HERE/f'stage{stage}_paired_summary.json').read_bytes())
    trials = (1,) if stage==79 else tuple(range(5))
    check(sha256(raw).hexdigest()==ref['public_rows_sha256'],'Input digest mismatch')
    check(public['stage']==ref['stage']==stage and public['trials']==ref['trials']==list(trials)
          and public['seeds']==ref['generation_seeds']==list(SEEDS),'Protocol mismatch')
    rows = {(r['snr_db'],r['image_index'],r['trial'],r['seed']):r for r in public['rows']}
    check(len(rows)==len(public['rows'])==ref['generations'] and
          set(rows)==set(product(SNR,IMAGES,trials,SEEDS)), 'Duplicate or incomplete panel')
    check(ref['images']==10 and len(public['signals'])==ref['physical_receptions']==20*len(trials),
          'Wrong source reception count')
    return rows, public['signals'], ref, trials


def audit_changes(rows,signals,snr,trials,summary):
    pairs = {f'{a}_vs_{b}':[0,0] for a,b in combinations(SEEDS,2)}
    for img,trial in product(IMAGES,trials):
        stem = f'snr{SNR[snr]}_image{img:02d}_trial{trial}'
        src = signals[stem]
        mask, before = bits(src['mask']), bits(src['before'])
        check(set(src['changed'])==set(pairs),'Seed pair coverage')
        after = {}
        for seed in SEEDS:
            row = rows[snr,img,trial,seed]
            check(row['key']==f'{stem}_seed{seed}' and row['direct']==rows[snr,img,trial,SEEDS[0]]['direct'],
                  'Seed pairing or direct score mismatch')
            y = after[seed] = bits(row['after_bits'])
            check(mask.bit_count()==row['masked'] and before.bit_count()==row['before'] and
                  y.bit_count()==row['after'] and not ((before^y)&~mask),'Mismatch flags')
            check((before&~y).bit_count()==row['repaired'] and (y&~before).bit_count()==row['spoiled'],
                  'Repair/spoil counts')
        for a,b in combinations(SEEDS,2):
            name = f'{a}_vs_{b}'
            changed = bits(src['changed'][name])
            check(not (changed&~mask) and not ((after[a]^after[b])&~changed)
                  and not (changed&~(after[a]|after[b])),'Inconsistent seed difference')
            pairs[name][0] += (changed&after[a]&after[b]).bit_count()
            pairs[name][1] += changed.bit_count()
    for name,(both,n) in pairs.items():
        target = summary['seed_pairs'][name]
        check((n,both,n-both)==(target['changed_ids'],target['different_but_both_wrong'],
                                 target['changed_correctness']),'Paired difference count mismatch')
    pairs['pooled'] = [sum(v) for v in zip(*pairs.values())]
    return {k:dict(both_wrong=a,changed=b,share=a/b if b else None) for k,(a,b) in pairs.items()}


def run(stage):
    rows,signals,ref,trials = load(stage)
    discrepancies = []
    output = {}

    def verify(x,y):
        diff = abs(x-y)
        check(diff<=1e-12,f'Mean mismatch {x} vs {y}')
        discrepancies.append(diff)

    # Rates use all 256 positions. Direct predictions are invariant across seeds.
    # Each omitted factor level is removed globally for this SNR. The remaining
    # factorial panel is balanced, so image, trial and seed weights stay equal.
    dimensions = {'image':IMAGES, 'trial':trials, 'seed':SEEDS}
    for snr in SNR:
        summary = ref['by_snr'][str(snr)]
        changes = audit_changes(rows,signals,snr,trials,summary)
        metrics = {}
        for m in METRICS:
            values = {}
            for idx in product(IMAGES,trials,SEEDS):
                r = rows[(snr,*idx)]
                if m=='residual_ter':
                    x,y = r['before']/256,r['after']/256
                else:
                    x,y = r['direct'][m],r['generated'][m]
                values[idx] = (x,y,y-x)
            means = [avg(v) for v in zip(*values.values())]
            target = summary['paired_generated_minus_direct'][m]
            verify(means[0],summary['direct'][m])
            verify(means[1],summary['generated'][m])
            verify(means[2],target['mean'])
            for i in IMAGES:
                verify(avg(v[2] for k,v in values.items() if k[0]==i),target['by_image'][i])
            for s in SEEDS:
                verify(avg(v[1] for k,v in values.items() if k[2]==s),summary['seed_means'][str(s)][m])
            result = dict(direct=means[0],generated=means[1],delta=means[2])
            for axis,(name,levels) in enumerate(dimensions.items()):
                if len(levels)==1:
                    result[name] = None  # Stage 79 has only one physical trial.
                    continue
                omitted = {level:avg(v[2] for k,v in values.items() if k[axis]!=level) for level in levels}
                verify(avg(omitted.values()),means[2])
                lo,hi = min(omitted.values()),max(omitted.values())
                result[name] = dict(low=lo,high=hi,span=hi-lo,
                                    omit_low=min(omitted,key=omitted.get),omit_high=max(omitted,key=omitted.get))
            metrics[m] = result
        output[snr] = dict(pair_changes=changes,metrics=metrics)
    for arm,field in [('direct','direct'),('generated','generated'),('change_in_generation_effect','delta')]:
        for m in METRICS:
            verify(output[8]['metrics'][m][field]-output[6]['metrics'][m][field],
                   ref['paired_8_minus_6'][arm][m]['mean'])
    return dict(stage=stage,checks=len(discrepancies),max_abs_error=max(discrepancies),results=output)


def display(result):
    print('stage',result['stage'],'checked',result['checks'],'max abs diff',result['max_abs_error'])
    for snr,group in result['results'].items():
        print(f'{snr} dB  generated - direct    interval / span (omitted levels for min, max)')
        for metric,row in group['metrics'].items():
            fields = []
            for axis in ('image','trial','seed'):
                r = row[axis]
                fields.append(f"{axis} NA" if r is None else
                              f"{axis} [{r['low']:.7f}, {r['high']:.7f}] / {r['span']:.7f} ({r['omit_low']},{r['omit_high']})")
            print(f"{metric:18} {row['delta']:+.7f}", *fields)
        for k,v in group['pair_changes'].items():
            pct = 'NA' if v['share'] is None else f"{v['share']:.3%}"
            print(f"{k} both wrong / different IDs {v['both_wrong']}/{v['changed']} = {pct}")


if __name__=='__main__':
    cli = ArgumentParser(description=__doc__)
    cli.add_argument('--stage',type=int,choices=(79,80),default=80)
    args = cli.parse_args()
    display(run(args.stage))
