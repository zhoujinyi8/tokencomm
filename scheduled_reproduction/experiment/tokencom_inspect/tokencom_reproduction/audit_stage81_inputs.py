"""Read-only validation of the matched no-class MaskGIT runs.

--check-inputs replays the pinned stage80 receipts and verifies the stage62
no-class controls. Without that switch, committed stage81 cases are checked
position by position. Only a complete panel emits stage81_token_audit.json.
"""
import argparse
from io import BytesIO
import json
from pathlib import Path

import numpy as np

from audit_stage79_inputs import (
    PINS, RUN, SEEDS, SNR, check, compare, decode, digest, inventory, panel,
    recount, summarize, tokens, verified, verify_case, verify_identity,
)
from audit_stage80_inputs import TRIALS, case_check, per_image_counts, previous_inputs


ARM = 'receiver_crc_without_cmi'
PLAN80_HASH = 'd496eb3217e7290e0e37c067440b972a8ca7987d06551bac96a48b6dfa334c2d'
AUDIT80_HASH = 'e79e02bf2ce080a5f2ada54b218e339400202d4430c731c3e5b41e7cfe1549e8'
PUBLIC80_HASH = 'd54b089f86857eb9259b6b093e11fcac697f2480e2036fe1cdc0823be6656f7f'
PLAN81_HASH = 'a9a5ce2b0f58613d9b7f77250c62cf2d9cfbb2fe7bfce9d1d7035e27821fc19e'
HELPERS = [Path(__file__).with_name(f'audit_stage{s}_inputs.py') for s in (79,80)]


def controls(cmi_sources):
    """Read the other, no-class path from the same pinned stage62 NPZ files."""
    result = {}
    for stem,src in cmi_sources.items():
        path = RUN/'stage62_matched_recovery'/(stem+'.json')
        receipt = decode(verified(path,src['reference_sha256']))
        latent = verified(path.with_suffix('.npz'),src['reference_ids_sha256'])
        with np.load(BytesIO(latent),allow_pickle=False) as f:
            base = tokens(f[ARM])
            check(tokens(f['direct'])==src['rx'] and tokens(f['ideal_correct_tokens'])==src['tx'],stem)
        row, = [r for r in receipt['rows'] if r['path']==ARM]
        stats = recount(src['tx'],src['rx'],src['mask'],base)
        check(row['correct_tokens']==256-stats['after'] and row['whole_image_ter']==stats['residual_ter'],
              'Historical no-class metrics '+stem)
        result[stem] = dict(src,reference=base)
    return result


def verify_stage80(inputs):
    old = decode(verified(RUN/'stage80_plan.json',PLAN80_HASH))
    audit = decode(verified(RUN/'stage80_token_audit.json',AUDIT80_HASH))
    check(audit['stage']==80 and audit['complete'] is True and audit['all_checks_passed'] is True
          and audit['plan_sha256']==PLAN80_HASH and audit['source_audits']==PINS,
          'Incomplete stage80 reference')
    for p,key in zip(HELPERS,('helper_sha256','audit_sha256')):
        verified(p,audit[key])
    cases = panel(old,80)
    verify_identity(old,inputs,'run_stage80_multiseed.py')
    trial_one = previous_inputs(old,inputs)
    hashes = audit['case_sha256']
    check(set(hashes)=={c['key'] for c in cases} and len(cases)==300,'Stage80 coverage')
    results = {}
    for c in cases:
        key = c['key']
        path = RUN/'stage80_cases'/(key+'.json')
        row = decode(verified(path,hashes[key]))
        results[key] = case_check(c,PLAN80_HASH,inputs[c['stem']],row,path.with_suffix('.npz').read_bytes(),trial_one)
    groups,pairs,baseline = summarize(cases,inputs,results,TRIALS)
    check(groups==audit['groups'] and pairs==audit['seed_pairs'] and baseline==audit['historical_baseline']
          and per_image_counts(cases,results)==audit['per_image_counts'],'Stage80 independent recount')
    return old,results


def bitmap(flags):
    return f"{int(''.join('1' if value else '0' for value in flags),2):064x}"


def verify_published(cases,inputs,results):
    public = decode(verified(RUN/'stage80_public_rows.json',PUBLIC80_HASH))
    check(public['plan_sha256']==PLAN80_HASH and len(public['rows'])==300 and
          len(public['signals'])==100, 'Stage80 public panel')
    for c,r in zip(cases,public['rows'],strict=True):
        key,stem = c['key'],c['stem']
        src = inputs[stem]
        signals = public['signals'][stem]
        ids,stats = results[key]
        check(all(c[k]==r[k] for k in ('key','image_index','snr_db','seed','trial')) and
              all(r[k]==stats[k] for k in ('masked','before','after','repaired','spoiled',
                  'masked_correct','unmasked_errors','ter_af','changed_vs_historical')),key)
        check(signals['mask']==bitmap(src['mask']) and
              signals['before']==bitmap(a!=b for a,b in zip(src['tx'],src['rx'])) and
              r['after_bits']==bitmap(a!=b for a,b in zip(src['tx'],ids)),key)


def check_plan(plan,old):
    check(plan['stage']==81 and plan['path']==ARM and type(plan['class_mode']) is int
          and plan['class_mode']==0 and type(plan['dummy_label']) is int and plan['dummy_label']==0,
          'Require the no-class path with placeholder zero')
    check(plan['stage80_plan_sha256']==PLAN80_HASH and plan['stage80_audit_sha256']==AUDIT80_HASH
          and plan['stage80_public_sha256']==PUBLIC80_HASH and plan['new_generations']==300
          and plan['reused_from_stage79']==0 and plan['probe_count']==2,
          'Mismatched stage80 provenance')
    for k in ('stage79_runner_sha256','cases','seeds','snr_db','images','trials','expected_cases',
              'threads','shards','generation_parameters','author_source_sha256','weights','source_sha256'):
        check(plan[k]==old[k],'Changed matched control '+k)
    for i,c in enumerate(plan['cases']):
        check(SEEDS[(i//2)%3]==c['seed'],'Unexpected seed order')
    return plan['cases']


def probe_case(case):
    return case['image_index']==0 and case['trial']==1 and case['seed']==SEEDS[0]


def verify_new(index,c,plan_hash,src,row,raw):
    key = c['key']
    check(row['origin']=='fresh' and not row.get('previous_receipt_sha256'),'Reused receipt '+key)
    check(type(row['dummy_label']) is int and row['dummy_label']==0,'Wrong placeholder '+key)
    check(type(row['dropped_steps']) is int and row['dropped_steps']==row['steps'] and row['steps']>0,
          'Missing dropped-class step '+key)
    check(row['probe_999_exact'] is (True if probe_case(c) else None),'Placeholder probe mismatch '+key)
    shard = (index//2)%3
    check(SEEDS[shard]==c['seed'],'Seed order '+key)
    return verify_case(c,plan_hash,src,row,raw,shard)


def paired_counts(cases,inputs,fresh,old):
    """Direction is fresh no-class output to supplied-class stage80 output."""
    groups = {}
    for s in SNR:
        selected = [c for c in cases if c['snr_db']==s]
        pairs = []
        for c in selected:
            key = c['key']
            x,y = fresh[key],old[key]
            check(all(x[1][k]==y[1][k] for k in ('masked','before','unmasked_errors')),
                  'Different reception '+key)
            pairs.append((inputs[c['stem']],x[0],y[0]))
        stats = compare(pairs)
        gain = sum(fresh[c['key']][1]['after']-old[c['key']][1]['after'] for c in selected)
        check(stats['newly_correct']-stats['newly_wrong']==gain,'Class transition mismatch')
        groups[str(s)] = stats
    return groups


def full_summary(cases,inputs,results,old):
    groups,pairs,baseline = summarize(cases,inputs,results,TRIALS)
    # Shared summarizer labels the stage79 arm. The input references here are
    # the separately checked no-class controls. Verify them again by key.
    mismatches = {}
    for c in cases:
        if c['seed']==SEEDS[0]:
            n = results[c['key']][1]['changed_vs_historical']
            if n:
                mismatches[c['stem']] = n
    check(mismatches==baseline['mismatches'] and baseline['frames']==100,'Historical no-class controls')
    baseline['path'] = ARM
    counts = per_image_counts(cases,results)
    for s in groups:
        for name in ('tokens','masked','masked_correct','unmasked_errors','before','after','repaired','spoiled'):
            check(sum(v[name] for v in groups[s].values())==sum(v[name] for v in counts[s]),name)
    transitions = paired_counts(cases,inputs,results,old)
    probes = [c['key'] for c in cases if probe_case(c)]
    check(len(probes)==2 and sum(r[1]['masked']>0 for r in results.values())==300,'Missing probes or masks')
    return dict(groups=groups,seed_pairs=pairs,historical_baseline=baseline,per_image_counts=counts,
                class_pairs_without_to_with=transitions,all_checks_passed=not mismatches,
                placeholder_probe_keys=probes,reported_probe_999_exact=len(probes))


def audit(check_inputs=False,require_complete=False):
    with_class = inventory(TRIALS)
    inputs = controls(with_class)
    old,previous = verify_stage80(with_class)
    verify_published(old['cases'],with_class,previous)
    plan_path = RUN/'stage81_plan.json'
    if check_inputs and not plan_path.is_file():
        return dict(source_receptions=len(inputs),paired_stage80_cases=len(previous),plan_available=False)
    raw = verified(plan_path,PLAN81_HASH)
    plan_hash,plan = digest(raw),decode(raw)
    cases = check_plan(plan,old)
    verify_identity(plan,inputs,'run_stage81_multiseed.py')
    if check_inputs:
        return dict(source_receptions=len(inputs),paired_stage80_cases=len(previous),plan_available=True,
                    planned=len(cases),plan_sha256=plan_hash)
    folder = RUN/'stage81_cases'
    keys = {c['key'] for c in cases}
    for path in folder.glob('*'):
        if path.suffix in ('.json','.npz') and '.partial.' not in path.name:
            check(path.stem in keys,'Unexpected artifact '+path.name)
    hashes,results = {},{}
    steps = 0
    for i,c in enumerate(cases):
        key = c['key']
        path = folder/(key+'.json')
        if not path.is_file():
            continue
        entry = path.read_bytes()
        row = decode(entry)
        results[key] = verify_new(i,c,plan_hash,inputs[c['stem']],row,path.with_suffix('.npz').read_bytes())
        hashes[key] = digest(entry)
        steps += row['dropped_steps']
    progress = dict(stage=81,plan_sha256=plan_hash,completed_cases=len(results),expected_cases=len(cases),
                    complete=len(results)==len(cases),reused_cases=0,fresh_cases=len(results),
                    counts_by_seed={str(k):sum(c['key'] in results for c in cases if c['seed']==k) for k in SEEDS},
                    counts_by_trial={str(t):sum(c['key'] in results for c in cases if c['trial']==t) for t in TRIALS})
    if not progress['complete']:
        check(not require_complete,f'Partial stage81 panel: {len(results)}/{len(cases)}')
        return progress
    outcome = full_summary(cases,inputs,results,previous)
    result = dict(**progress,**outcome,source_audits=PINS,case_sha256=hashes,stage80_plan_sha256=PLAN80_HASH,
                  stage80_audit_sha256=AUDIT80_HASH,stage80_public_sha256=PUBLIC80_HASH,
                  audit_sha256=digest(Path(__file__).read_bytes()),
                  helper_sha256={p.name:digest(p.read_bytes()) for p in HELPERS},path=ARM,class_mode=0,dummy_label=0,
                  reported_dropped_steps=steps,distinct_receptions=len(inputs),paired_stage80_cases=len(previous),
                  positions_compared=len(results)*256,unmasked_edits=0,model_calls_by_auditor=0,paper_baseline_ready=False,
                  definitions='TER_af = masked matches / all positions. Residual TER = final mismatches / all positions. Class pairs compare stage81 without class to stage80 with supplied class, paired by SNR, image, trial, seed.',
                  limitations='Ten development images. Five receptions per SNR per image, each shared across seeds and class conditions. Label dropout and two 999 probes are runner receipts. This auditor compares saved IDs, not model execution or image quality.')
    output = RUN/'stage81_token_audit.json'
    content = (json.dumps(result,indent=2,sort_keys=True,allow_nan=False)+'\n').encode()
    if output.exists():
        check(output.read_bytes()==content,'Existing audit differs, preserving prior result')
    else:
        with output.open('xb') as f:
            f.write(content)
    return {k:v for k,v in result.items() if k not in ('case_sha256','groups','seed_pairs','per_image_counts')}


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--check-inputs',action='store_true')
    parser.add_argument('--require-complete',action='store_true')
    result = audit(**vars(parser.parse_args()))
    print(json.dumps(result,indent=2))
    if result.get('all_checks_passed') is False:
        raise SystemExit('Original-seed IDs differ from the stage62 no-class path. See audit for discrepancies.')
