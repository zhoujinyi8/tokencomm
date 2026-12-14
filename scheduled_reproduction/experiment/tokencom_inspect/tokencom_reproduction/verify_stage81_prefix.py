"""Accumulate complete paired stage81 trial blocks only. No model or original images required.

The estimate is class supplied minus class absent. Seeds and trials are nested in ten
images. For each SNR resample the same complete images with replacement. Preserve
all pairings across methods, seeds, trial indices and SNRs. No multiple-testing correction.
"""
import argparse
import hashlib
from itertools import product
import json
from pathlib import Path
import numpy as np
from verify_multiseed import check, validate, compare, values, paired, label, NAMES, SNRS, SEEDS, bits
from verify_stage81_cmi import PLAN, PUBLIC, BASE, ARCHIVE, analyze, digest, load, transition

HERE=Path(__file__).resolve().parent
TRIAL1_SHA='12543b0fe8550341a57569c2d65d0a9ce08e4d026b3d0654e994bb59a0c5e56c'
SCORE_LOCK='ea4609b27bbba3f856a75e5a71d1e53deb691aa6481a635eb11b03ae7aafc5b4'
DEFAULT=HERE/'evidence' if (HERE/'evidence').is_dir() else HERE.parent.parent.parent/'evidence'


def verify_block(index,doc,audit,quality,cases,parent):
    rows=validate(doc,81,[index])
    check(doc['plan_sha256']==PLAN and doc['stage80_public_sha256']==PUBLIC,'plan metadata')
    for rec in [quality,audit]:
        check(rec['stage']==81 and rec['trials']==[index] and rec['plan_sha256']==PLAN and rec['subset_only'] is True,
              'wrong block')
    check(audit['all_checks_passed'] and audit['unmasked_edits']==0 and audit['historical_frames']==20 and
          audit['matched_historical_ids']==5120 and quality['complete'] and quality['stage62_seed_exact_ids']==20 and
          quality['cases']==60 and quality['source_receptions']==20 and quality['score_lock_sha256']==SCORE_LOCK,'control')
    keys={c['key'] for c in cases if c['trial']==index}
    check(len(keys)==60 and keys==set(audit['case_sha256'])=={r['key'] for r in doc['rows']} and
          {k+'.json' for k in keys}==set(quality['case_sha256']),'receipt coverage')
    for record in (audit,quality):
        for h in record['case_sha256'].values():bits(h)
    check(sum(r['dropped_steps'] for r in rows.values())==audit['dropped_steps'],'drop count')
    check(audit['placeholder_probes']==(2 if index==1 else 0),'probe count')
    for snr in SNRS:
        sub=[]
        for key,row in rows.items():
            if key[0]==snr:
                flag=doc['signals'][row['key'].split('_seed')[0]]
                sub.append(transition(row,parent[key],flag))
        ref=audit['class_pairs_without_to_with'][str(float(snr))]
        check(len(sub)==ref['frames']==30 and ref['tokens']==7680,'frames')
        tally={name:sum(x[name] for x in sub) for name in sub[0]}
        for a,b in [('changed_ids','changed'),('newly_correct','fixed'),('newly_wrong','spoiled'),
                    ('both_wrong_different','changed_both_wrong'),('masked','masked')]:
            check(ref[a]==tally[b],'cross-check '+a)
        check(ref['changed_correctness']==tally['fixed']+tally['spoiled'] and
              sum(x['changed']>0 for x in sub)==ref['changed_frames'],'correctness changes')
        check(abs(ref['changed_fraction_of_mask']-tally['changed']/tally['masked'])<1e-12,'mask share')
    return rows


def join(blocks):
    check(2<=len(blocks)<=5,'need 2 to 5 complete trials')
    result=dict(stage=81,plan_sha256=PLAN,stage80_public_sha256=PUBLIC,trials=[],seeds=SEEDS,rows=[],signals={})
    for t,block in enumerate(blocks):
        check(block['trials']==[t] and block['stage']==81 and block['seeds']==SEEDS,'missing or reordered trial')
        check(not (result['signals'].keys() & block['signals'].keys()),'overlapping receptions')
        result['trials'].append(t)
        result['rows'].extend(block['rows'])
        result['signals'].update(block['signals'])
    check(len(result['rows'])==60*len(blocks) and len(result['signals'])==20*len(blocks),'total coverage')
    return result


def supplements(effect,draws):
    check(effect.ndim==4 and effect.shape[0]==10 and 2<=effect.shape[1]<=5 and effect.shape[2:]==(3,4),
          'expected image x trial x seed x metric')
    check(np.isfinite(effect).all(),'nonfinite effect')
    # Equal weighting, because a full grid is required.
    by_trial=effect.mean(axis=2)
    avg=by_trial.mean(axis=1)
    leave=(avg.sum(axis=0)-avg)/9.
    signs=np.array([-1,1,-1,1])
    per_trial=by_trial*signs
    seed_variation=((effect-by_trial[:,:,None,:])**2).mean(axis=(0,1,2))
    trial_variation=by_trial.var(axis=1).mean(axis=0)
    check(np.allclose(seed_variation+trial_variation,effect.var(axis=(1,2)).mean(axis=0),rtol=0,atol=1e-12),
          'variance decomposition')
    trial_effects={}
    for t in range(effect.shape[1]):
        trial_effects[str(t)]=dict(paired=paired(by_trial[:,t],draws),
             by_seed={str(seed):label(effect[:,t,z].mean(axis=0)) for z,seed in enumerate(SEEDS)})
    return dict(by_trial=trial_effects,trial0_minus_trial1=paired(by_trial[:,0]-by_trial[:,1],draws),
                positive_every_trial=label((per_trial.min(axis=1)>0).sum(axis=0)),
                negative_every_trial=label((per_trial.max(axis=1)<0).sum(axis=0)),
                improved_at_every_trial_seed=label(((effect*signs).min(axis=(1,2))>0).sum(axis=0)),
                leave_one_image_low=label(leave.min(axis=0)),leave_one_image_high=label(leave.max(axis=0)),
                rms_across_seeds=label(np.sqrt(seed_variation)),rms_across_trial_means=label(np.sqrt(trial_variation)))


def token_coverage(before, mask, absent, supplied):
    """A per-position oracle across the six generated candidates, excluding direct."""
    check(len(absent) == len(supplied) == 3, "three seeds per arm")
    full = (1 << 256) - 1
    candidates = [*absent, *supplied]
    check(all(type(v) is int and 0 <= v <= full for v in [mask, before, *candidates]), "256-bit map")
    check(all(not ((before ^ v) & ~mask) for v in candidates), "outside mask")
    common = full
    for v in candidates:
        common &= v
    out = dict(positions=256, masked=mask.bit_count(), before=before.bit_count(),
               masked_errors=(mask & before).bit_count(), masked_intact=(mask & ~before).bit_count(),
               intact_lost_by_all=(common & ~before).bit_count(),
               original_still_wrong_in_all=(common & before).bit_count(),
               generated_oracle_errors=common.bit_count())
    for arm, errors in (("absent", absent), ("supplied", supplied)):
        out[arm+"_repairs"] = sum((before & ~e).bit_count() for e in errors)
        out[arm+"_damage"] = sum((e & ~before).bit_count() for e in errors)
        out[arm+"_after"] = sum(e.bit_count() for e in errors)
    return out


def panel_coverage(keys, no, yes, flags, group):
    rows = []
    for s, i, t in keys:
        indexes = [(s, i, t, z) for z in SEEDS]
        f = flags[no[indexes[0]]["key"].split("_seed")[0]]
        rows.append(token_coverage(bits(f["before"]), bits(f["mask"]),
                                  [bits(no[k]["after_bits"]) for k in indexes],
                                  [bits(yes[k]["after_bits"]) for k in indexes]))
    total = {k: sum(row[k] for row in rows) for k in rows[0]}
    n = total["positions"]
    check(n == len(rows)*256 and len(rows)*3 == group["generated_rows"], "distinct receptions")
    check(total["masked_errors"] + total["masked_intact"] == total["masked"], "partition")
    floor = total["generated_oracle_errors"]
    check(floor == total["intact_lost_by_all"] + total["original_still_wrong_in_all"], "oracle partition")
    check(abs(total["before"]/n - group["direct"]["residual_ter"]) < 1e-12, "direct coverage")
    for arm, metric in (("absent", "generated"), ("supplied", "supplied_class")):
        errors = total[arm+"_after"]
        check(errors == 3*total["before"] - total[arm+"_repairs"] + total[arm+"_damage"], "repair balance")
        check(errors >= 3*floor and abs(errors/(3*n) - group[metric]["residual_ter"]) < 1e-12, "bound")
    total["oracle_minus_direct_pp"] = 100 * (floor - total["before"])/n
    total["definition"] = ("One count per received position. Arm-specific totals include three seeds. "
                           "The oracle can select any of the six generated IDs separately at each position "
                           "with knowledge of the transmitted ID. Direct reception is excluded from its choices.")
    return total


def vote_counts(mask, before, errors, differences):
    """Choose by seed agreement alone. Error bitmaps enter only in the scoring step."""
    check(len(errors) == len(differences) == 3, "expected three error and three difference maps")
    check(all(type(x) is int and 0 <= x < 1 << 256 for x in [mask, before, *errors, *differences]), "bitmap")
    check(all(not ((v ^ before) & ~mask) for v in errors), "outside mask")
    equal = []
    for d, (j, k) in zip(differences, ((0, 1), (0, 2), (1, 2))):
        check(not (d & ~mask or (errors[j] ^ errors[k]) & ~d or d & ~(errors[j] | errors[k])),
              "impossible agreement")
        equal.append(mask & ~d)
    e01, e02, e12 = equal
    unanimous = e01 & e02 & e12
    check((e01 & e02 | e01 & e12 | e02 & e12) == unanimous, "inconsistent equality")
    majority = e01 | e02 | e12
    chosen_errors = (errors[0] & (e01 | e02)) | (errors[1] & e12)
    result = {}
    for label, accepted in (("majority", majority), ("unanimous", unanimous)):
        after = (before & ~accepted) | (chosen_errors & accepted)
        result[label] = dict(masked=mask.bit_count(), before=before.bit_count(),
                             accepted=accepted.bit_count(), repaired=(before & ~after).bit_count(),
                             spoiled=(after & ~before).bit_count(), after=after.bit_count())
    return result


def consensus(s, trials, no, yes, flags_no, flags_yes, draws):
    rows = []
    for i, t in product(range(10), trials):
        first = no[s, i, t, SEEDS[0]]["key"].split("_seed")[0]
        for arm, grid, f in (("absent", no, flags_no[first]), ("supplied", yes, flags_yes[first])):
            errors = [bits(grid[s, i, t, z]["after_bits"]) for z in SEEDS]
            diffs = [bits(f["changed"][f"{z}_vs_{w}"]) for z in SEEDS for w in SEEDS if z < w]
            by_rule = vote_counts(bits(f["mask"]), bits(f["before"]), errors, diffs)
            for rule, counts in by_rule.items():
                rows.append(dict(snr_db=s, trial=t, image_index=i, arm=arm, rule=rule, **counts))
    stats = {}
    for arm, rule in product(("absent", "supplied"), ("majority", "unanimous")):
        batch = [r for r in rows if r["arm"] == arm and r["rule"] == rule]
        check(len(batch) == 10 * len(trials), "consensus coverage")
        totals = {k: sum(v[k] for v in batch) for k in ("before", "after", "masked", "accepted", "repaired", "spoiled")}
        check(totals["after"] == totals["before"] + totals["spoiled"] - totals["repaired"], "vote balance")
        per_image = np.array([v["after"] - v["before"] for v in batch]).reshape(10, len(trials)).mean(1)/256
        interval = np.quantile(per_image[draws].mean(axis=1), [.025, .975])
        stats[arm+"_"+rule] = dict(**totals, residual_ter=totals["after"]/(len(batch)*256),
             minus_direct=dict(mean=float(per_image.mean()), ci95=interval.tolist(),
                               better_images=int((per_image < 0).sum()), by_image=per_image.tolist()))
    return dict(rows=rows, summaries=stats, scope="Exploratory receiver-side seed consensus. Abstentions keep the received ID. Counts include only CRC-masked positions in accepted, even if the accepted ID is identical to the input. No new image scores.")


def summarize(folder,n):
    plan=load(folder/'stage81_plan.json',PLAN)
    base=load(folder/'stage80_plan.json',BASE)
    check(plan['cases']==base['cases'] and plan['path']=='receiver_crc_without_cmi' and plan['class_mode']==0,'plan')
    score_lock=load(folder/'stage81_score_lock.json',SCORE_LOCK)
    check(score_lock['plan_sha256']==PLAN and score_lock['path']==plan['path'],'scoring lock')
    old=load(folder/'stage80_public_rows.json',PUBLIC)
    historical=load(folder/'stage81_factorial_rows.json',ARCHIVE)
    parent=validate(old,80)
    blocks=[]
    pins={}
    for i in range(n):
        tag='stage81_trial'+str(i)
        p=folder/(tag+'_public_rows.json')
        raw=load(p,TRIAL1_SHA if i==1 else None)
        a=folder/(tag+'_token_audit.json')
        b=folder/(tag+'_score_summary.json')
        verify_block(i,raw,load(a),load(b),plan['cases'],parent)
        pins.update({x.name:digest(x) for x in (p,a,b)})
        blocks.append(raw)
    combined=join(blocks)
    result=analyze(combined,old,historical,False,prefix=n)
    result['limits']=('Ten development images with fixed generation seeds. The class-free arm disables class '
                      'conditioning. Its supplied-class control uses the true class. No transmission cost for '
                      'that class or independent holdout test is included. Paired trial indices across SNR do '
                      'not imply identical channel noise. Seed votes are exploratory token-level diagnostics.')
    no=validate(combined,81,list(range(n)))
    draws=np.random.default_rng(7906).integers(0,10,size=(20000,10))
    previous=load(folder/'stage81_trial1_paired_summary.json')
    check(previous['public_rows_sha256']==TRIAL1_SHA,'first block reference')
    for s in SNRS:
        keys=list(product([s],range(10),range(n),SEEDS))
        data=np.array([np.subtract(values(parent[k],'generated'),values(no[k],'generated')) for k in keys]).reshape(10,n,3,4)
        extras=supplements(data,draws)
        g=result['by_snr'][str(s)]
        g['candidate_coverage']=panel_coverage(product([s],range(10),range(n)),no,parent,combined['signals'],g)
        g['seed_consensus']=consensus(s,range(n),no,parent,combined['signals'],old['signals'],draws)
        compare(paired(data.mean(axis=(1,2)),draws),g['supplied_minus_absent'])
        compare(extras['by_trial']['1']['paired'],previous['by_snr'][str(s)]['supplied_minus_absent'])
        extra=extras['by_trial']['0']['paired']
        for m in NAMES:
            expected=extra[m]['mean']-previous['by_snr'][str(s)]['supplied_minus_absent'][m]['mean']
            check(abs(extras['trial0_minus_trial1'][m]['mean']-expected)<1e-12,'orientation')
        g['class_sensitivity']=extras
    result.update(block_sha256=pins,parent_public_sha256=PUBLIC,complete_cases=n*60,pending_cases=(5-n)*60,
                  scope='Each stage81 generation counts once. Only trial 1 includes two additional dummy-label probes. The 10 images are the bootstrap units. Whole-trial and seed sensitivity are post hoc descriptive diagnostics.',
                  effect_note='Positive/negative every trial refers to favorable/unfavorable directions after orienting each metric. RMS across seeds is centered per reception. Trial variability uses means across seeds, centered within image.')
    return result


def verify(folder,n=2,write=False):
    result=summarize(folder,n)
    target=folder/('stage81_trials'+''.join(map(str,range(n)))+'_summary.json')
    if write and not target.exists():
        with target.open('xb') as f:f.write((json.dumps(result,indent=2,allow_nan=False)+'\n').encode())
    compare(result,load(target))
    print('Verified stage81 cumulative',result['generations'],'matched pairs',
          result['physical_receptions'],'receptions',result['matched_historical_ids'],'historical IDs')
    for s,g in result['by_snr'].items():
        d=g['supplied_minus_absent']['clip_clipped']
        print(s,'dB CLIP class effect',d['mean'],d['ci95'])
    return result


if __name__=='__main__':
    cli=argparse.ArgumentParser()
    cli.add_argument('--evidence',type=Path,default=DEFAULT)
    cli.add_argument('--trials',type=int,choices=range(2,6),default=2)
    cli.add_argument('--write',action='store_true')
    opts=cli.parse_args()
    verify(opts.evidence,opts.trials,opts.write)
