"""Recount w=0 vs w=1 paired class-information effects from anonymized outputs.
--trial1 selects the same second reception that formed the stage79 subset.
"""
import argparse
import hashlib
import json
from itertools import product
from pathlib import Path
import numpy as np
from verify_multiseed import NAMES, SEEDS, SNRS, TRIALS, bits, check, compare, label, paired, stem, summarize, validate, values

ROOT=Path(__file__).resolve().parent
BASE='d496eb3217e7290e0e37c067440b972a8ca7987d06551bac96a48b6dfa334c2d'
PUBLIC='d54b089f86857eb9259b6b093e11fcac697f2480e2036fe1cdc0823be6656f7f'
PLAN='a9a5ce2b0f58613d9b7f77250c62cf2d9cfbb2fe7bfce9d1d7035e27821fc19e'
ARCHIVE='35ccba1c3d508aa7ac0778beb957538189ff5f988e60836357f0cc20edc7b9f3'
TOL=dict(lpips_normalized=1e-5,psnr_raw=1e-4,clip_clipped=1e-5)


def digest(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def load(p,pin=None):
    data=p.read_bytes()
    if pin:check(hashlib.sha256(data).hexdigest()==pin,p.name)
    return json.loads(data)


def transition(no,yes,signals):
    k=no['key']
    for key in ['key','image_index','snr_db','trial','seed','direct','before','masked','unmasked_errors']:
        check(no[key]==yes[key],k+' matched '+key)
    probe=(no['trial'],no['image_index'],no['seed'])==(1,0,SEEDS[0])
    check(no['dummy_label']==0 and no['steps']==no['dropped_steps'] and no['steps']>0,'dropout')
    check(no['probe_999_exact'] is (True if probe else None),'placeholder reproducibility')
    a,b,d=map(bits,[no['after_bits'],yes['after_bits'],no['changed_vs_cmi_bits']])
    check(not d&~bits(signals['mask']) and not (a^b)&~d and not d&~(a|b),'invalid class difference')
    check(a.bit_count()==no['after'] and b.bit_count()==yes['after'],'after count')
    return dict(changed=d.bit_count(),fixed=(a&~b).bit_count(),spoiled=(b&~a).bit_count(),
                changed_both_wrong=(a&b&d).bit_count(),masked=bits(signals['mask']).bit_count())


def verify_cycle(no,yes,flags,alt):
    # Any closed path through two seeds and two class conditions has zero or >=2 changes.
    for x in SEEDS:
        for y in SEEDS:
            if y<=x:continue
            k=f'{x}_vs_{y}'
            a,b,c,d=map(bits,[no[x]['changed_vs_cmi_bits'],no[y]['changed_vs_cmi_bits'],
                              flags['changed'][k],alt['changed'][k]])
            check(not ((a&~(b|c|d))|(b&~(a|c|d))|(c&~(a|b|d))|(d&~(a|b|c))),'class-seed cycle')


def paired_estimates(matrix,draws):
    # Each resample contains all seed and trial values of every selected image.
    check(matrix.ndim==4 and matrix.shape[0]==10 and matrix.shape[2:]==(3,4),'paired axes')
    return paired(matrix.mean(axis=(1,2)),draws)


def analyze(raw,old,archived,trial1,*,prefix=None):
    trials=[1] if trial1 else TRIALS[81]
    if prefix is not None:
        check(not trial1 and type(prefix) is int and 2<=prefix<=5,'invalid reception prefix')
        trials=list(range(prefix))
    no=validate(raw,81,trials)
    yes=validate(old,80)
    check(raw['stage80_public_sha256']==PUBLIC,'paired provenance')
    report=summarize(raw,81,trials)
    draws=np.random.default_rng(7906).integers(0,10,size=(20000,10))
    history={(v['snr_db'],v['image_index'],v['trial']):v for v in archived['rows']}
    count,steps,controls,drift=0,0,0,0.
    grouped={}
    for s in SNRS:
        pairs=[]
        for i,t in product(range(10),trials):
            key=stem(s,i,t)
            flags,alt=raw['signals'][key],old['signals'][key]
            check(all(flags[m]==alt[m] for m in ('mask','before')),'different CRC input')
            verify_cycle({z:no[s,i,t,z] for z in SEEDS},{z:yes[s,i,t,z] for z in SEEDS},flags,alt)
            for z in SEEDS:
                a,b=no[s,i,t,z],yes[s,i,t,z]
                pairs.append(transition(a,b,flags))
                count+=a['probe_999_exact'] is True
                steps+=a['dropped_steps']
                if z==SEEDS[0]:
                    h=history[s,i,t]
                    check(h['mask_crc']==flags['mask'] and h['paths']['direct']['after_bits']==flags['before'] and
                          h['diffs']['crc_cmi']==a['changed_vs_cmi_bits'],'replayed input and transitions')
                    for r,name in [(a,'receiver_crc_without_cmi'),(b,'receiver_crc_with_cmi')]:
                        v=h['paths'][name]
                        check(r['after_bits']==v['after_bits'] and r['changed_vs_historical']==0,'historical control')
                        for m,tol in TOL.items():
                            gap=abs(v[m]-r['generated'][m])
                            check(gap<=tol,'historical metric drift')
                            drift=max(drift,gap)
                    controls+=1
        totals={k:sum(p[k] for p in pairs) for k in pairs[0]}
        check(totals['changed']==totals['fixed']+totals['spoiled']+totals['changed_both_wrong'],'recount')
        group=report['by_snr'][str(s)]
        shape=(10,len(trials),3,4)
        def grid(rows,method):
            return np.array([values(rows[s,i,t,z],method) for i,t,z in product(range(10),trials,SEEDS)]).reshape(shape)
        baseline,missing,given=grid(no,'direct'),grid(no,'generated'),grid(yes,'generated')
        effect=given-missing
        check(abs(effect[...,0].sum()*256-totals['spoiled']+totals['fixed'])<1e-8,'token net')
        group.update(supplied_class=label(given.mean((0,1,2))),supplied_minus_direct=paired_estimates(given-baseline,draws),
                     supplied_minus_absent=paired_estimates(effect,draws),
                     supplied_minus_absent_by_seed={str(z):label(effect[:,:,j,:].mean((0,1))) for j,z in enumerate(SEEDS)},
                     all_seeds_improved={m:int((np.min(effect[...,j].mean(axis=1)*(1 if j in (1,3) else -1),axis=1)>0).sum())
                                         for j,m in enumerate(NAMES)},
                     class_changes=totals,mean_changed_with_class=totals['changed']/len(pairs),
                     changed_fraction_in_mask=totals['changed']/totals['masked'])
        grouped[s]=effect
    check(count==2 and controls==len(no)//3,'probe or control count')
    report.update(subset_only=len(trials)<len(TRIALS[81]),placeholder_checks=count,historical_controls=controls,classes_dropped_steps=steps,
                  historical_max_abs_drift=drift,matched_historical_ids=controls*256,
                  class_effect_8_minus_6=paired_estimates(grouped[8]-grouped[6],draws),
                  interpretation='generated is class-free. supplied_minus_absent means stage80 w=1 minus stage81 w=0, with the same exact CRC input and generation seed. A positive difference favors w=1 only for PSNR and CLIP. Class airtime is omitted. The two dummy-label probes are separate from the panel.')
    return report


def verify(folder,trial1=False,write=False):
    tag='stage81_trial1' if trial1 else 'stage81'
    plan=load(folder/'stage81_plan.json',PLAN)
    base=load(folder/'stage80_plan.json',BASE)
    path=folder/(tag+'_public_rows.json')
    raw=load(path)
    check(plan['path']=='receiver_crc_without_cmi' and plan['class_mode']==0 and plan['cases']==base['cases'] and
          plan['stage80_plan_sha256']==BASE and plan['stage80_public_sha256']==PUBLIC and raw['plan_sha256']==PLAN,'plan')
    audit=load(folder/(tag+'_token_audit.json'))
    scores=load(folder/(tag+'_score_summary.json'))
    lock=folder/'stage81_score_lock.json'
    keys={c['key'] for c in plan['cases'] if not trial1 or c['trial']==1}
    check(keys=={r['key'] for r in raw['rows']}==set(audit['case_sha256']) and
          set(scores['case_sha256'])=={k+'.json' for k in keys},'coverage')
    check(audit['all_checks_passed'] and scores['complete'] and scores['stage62_seed_exact_ids']==len(keys)//3
          and audit['plan_sha256']==scores['plan_sha256']==PLAN and scores['score_lock_sha256']==digest(lock),'audits')
    result=analyze(raw,load(folder/'stage80_public_rows.json',PUBLIC),
                   load(folder/'stage81_factorial_rows.json',ARCHIVE),trial1)
    step_field='dropped_steps' if trial1 else 'reported_dropped_steps'
    count_field='placeholder_probes' if trial1 else 'reported_probe_999_exact'
    check(audit[step_field]==result['classes_dropped_steps'] and audit[count_field]==result['placeholder_checks']
          and audit['unmasked_edits']==0,'audit dropout totals')
    pairs=audit['class_pairs_without_to_with']
    for snr,group in result['by_snr'].items():
        actual=group['class_changes']
        reference=pairs.get(str(float(snr)),pairs.get(snr))
        check(reference and reference['frames']==group['generated_rows'] and
              reference['tokens']==256*group['generated_rows'],'paired frame count')
        for src,dst in [('changed_ids','changed'),('newly_correct','fixed'),('newly_wrong','spoiled'),
                        ('both_wrong_different','changed_both_wrong'),('masked','masked')]:
            check(reference[src]==actual[dst],'paired '+src)
        check(reference['changed_correctness']==actual['fixed']+actual['spoiled'],'change of correctness')
        check(abs(reference['changed_fraction_of_mask']-group['changed_fraction_in_mask'])<1e-12,
              'changed mask share')
    check(load(lock)['plan_sha256']==PLAN and load(lock)['path']=='receiver_crc_without_cmi','score settings')

    if not trial1 and (folder/'stage81_trial1_public_rows.json').is_file():
        earlier=load(folder/'stage81_trial1_public_rows.json')
        now={v['key']:v for v in raw['rows']}
        validate(earlier,81,[1])
        check(all(now[v['key']]==v for v in earlier['rows']) and
              all(raw['signals'][k]==v for k,v in earlier['signals'].items()),'trial 1 changed')
        result['unchanged_trial1_rows']=60
    result.update(public_rows_sha256=digest(path),stage80_public_sha256=PUBLIC)
    target=folder/(tag+'_paired_summary.json')
    if write and not target.exists():
        target.write_bytes((json.dumps(result,indent=2,allow_nan=False)+'\n').encode())
    compare(result,load(target))
    print('Verified 81',result['generations'],'generations',result['physical_receptions'],'receptions and 2 placeholder checks')
    for s,b in result['by_snr'].items():
        print(s,'dB supplied minus absent', {k:round(v['mean'],7) for k,v in b['supplied_minus_absent'].items()})
    return result


if __name__=='__main__':
    cli=argparse.ArgumentParser()
    default=ROOT/'evidence' if (ROOT/'evidence').exists() else ROOT.parent.parent.parent/'evidence'
    cli.add_argument('--evidence',type=Path,default=default)
    cli.add_argument('--write',action='store_true')
    cli.add_argument('--trial1',action='store_true')
    args=cli.parse_args()
    verify(args.evidence,args.trial1,args.write)
