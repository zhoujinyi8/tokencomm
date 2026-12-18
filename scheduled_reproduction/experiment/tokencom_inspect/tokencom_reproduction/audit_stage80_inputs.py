"""Verify stage80, including the exact provenance of 60 reused stage79 cases.

No neural network, image decoding or new physical channel calls. Run after
the matching stage79 audit. --check-inputs reads only, --require-complete
also fails on a partial panel. A missing JSON receipt never counts as a case.
"""
import argparse
import json
from itertools import product
from pathlib import Path

from audit_stage79_inputs import (
    PINS, RUN, SEEDS, SNR, check, decode, digest, inventory, panel,
    summarize, verified, verify_case, verify_identity,
)


TRIALS = tuple(range(5))
HELPER = Path(__file__).with_name('audit_stage79_inputs.py')


def previous_inputs(plan, inputs):
    old_hash = plan['stage79_plan_sha256']
    check(old_hash=='825216af80d8968e740435395cd9b31fa5e5567fe372cc778208e79e7056c47a','Stage79 plan changed')
    old = decode(verified(RUN/'stage79_plan.json',old_hash))
    check(plan['stage79_runner_sha256']==old['runner_sha256'] and
          plan['new_generations']==240 and plan['reused_from_stage79']==60,'Unexpected source plan')
    frozen = decode(verified(RUN/'stage79_token_audit.json',plan['stage79_audit_sha256']))
    check(frozen['stage']==79 and frozen['all_checks_passed'] is True and frozen['complete'] is True
          and frozen['completed_cases']==frozen['expected_cases']==60 and frozen['plan_sha256']==old_hash,
          'Incomplete or invalid stage79 evidence')
    check(frozen['source_audits']==PINS and frozen['audit_sha256']==digest(HELPER.read_bytes()),
          'Stage79 audit implementation changed')
    for name in ('author_source_sha256','weights','generation_parameters','source_sha256','threads',
                 'path','class_mode','seeds','snr_db','images'):
        check(plan[name]==old[name],f'Changed stage79 control: {name}')
    previous = panel(old)
    verify_identity(old,inputs)
    hashes = frozen['case_sha256']
    check(set(hashes)=={c['key'] for c in previous},'Unexpected stage79 receipts')
    records,items = {},{}
    for c in previous:
        key = c['key']
        path = RUN/'stage79_cases'/(key+'.json')
        receipt = decode(verified(path,hashes[key]))
        result = verify_case(c,old_hash,inputs[c['stem']],receipt,path.with_suffix('.npz').read_bytes())
        items[key] = result
        records[key] = (hashes[key],receipt,result)
    trial_one = {c['stem']:inputs[c['stem']] for c in previous}
    groups,pairs,reference = summarize(previous,trial_one,items)
    check(groups==frozen['groups'] and pairs==frozen['seed_pairs'] and
          reference==frozen['historical_baseline'] and reference['changed_ids']==0,
          'Independent stage79 recount differs')
    return records


def verify_origin(c,receipt,records,verified_result):
    key = c['key']
    if c['trial']==1:
        check(receipt['origin']=='stage79' and key in records,'Invalid reuse designation '+key)
        previous_hash,previous,expected = records[key]
        check(receipt['previous_receipt_sha256']==previous_hash,'Changed receipt lineage '+key)
        check(verified_result==expected,'Reused IDs or outcome differ '+key)
        check(receipt==dict(previous,origin='stage79',previous_receipt_sha256=previous_hash,
                            plan_sha256=receipt['plan_sha256']),'Changed reused fields or archive '+key)
    else:
        check(receipt['origin']=='fresh' and key not in records and
              not receipt.get('previous_receipt_sha256'),'Unexpected reused case '+key)


def case_check(case,plan_hash,source,receipt,array,records):
    shard = case['image_index']%2 if case['trial']==1 else (case['image_index']+case['trial'])%3
    outcome = verify_case(case,plan_hash,source,receipt,array,shard)
    verify_origin(case,receipt,records,outcome)
    return outcome


def per_image_counts(cases,results):
    """Keep trial and seed nesting explicit, with equal image weights."""
    index = {(c['snr_db'],c['image_index'],c['trial'],c['seed']):c['key'] for c in cases}
    out = {}
    for snr in SNR:
        rows = []
        for i in range(10):
            scores = [results[index[snr,i,t,k]][1] for t,k in product(TRIALS,SEEDS)]
            row = {name:sum(r[name] for r in scores) for name in
                   ('before','after','repaired','spoiled','masked','masked_correct','unmasked_errors')}
            row.update(image_index=i,source_receptions=len(TRIALS),cases=len(scores),tokens=256*len(scores))
            check(row['before']-row['after']==row['repaired']-row['spoiled'],'Per-image identity')
            rows.append(row)
        out[str(snr)] = rows
    return out


def audit(check_inputs=False,require_complete=False):
    inputs = inventory(TRIALS)
    path = RUN/'stage80_plan.json'
    if check_inputs and not path.is_file():
        return dict(source_receptions=len(inputs),plan_available=False)
    raw = path.read_bytes()
    plan_hash,plan = digest(raw),decode(raw)
    cases = panel(plan,80)
    check(plan['shards']==3, 'Unexpected fresh-worker layout')
    verify_identity(plan,inputs,'run_stage80_multiseed.py')
    old = previous_inputs(plan,inputs)
    check(set(old)=={c['key'] for c in cases if c['trial']==1},'Expected exactly the original subpanel')
    if check_inputs:
        return dict(source_receptions=len(inputs),plan_available=True,planned=len(cases),
                    previous_cases_verified=len(old),plan_sha256=plan_hash)
    target = RUN/'stage80_cases'
    keys = {c['key'] for c in cases}
    for path in target.glob('*'):
        if path.suffix in ('.json','.npz') and '.partial.' not in path.name:
            check(path.stem in keys,'Unexpected receipt or array '+path.name)
    hashes,results = {},{}
    for c in cases:
        key = c['key']
        path = target/(key+'.json')
        if not path.is_file():
            continue
        entry = path.read_bytes()
        results[key] = case_check(c,plan_hash,inputs[c['stem']],decode(entry),path.with_suffix('.npz').read_bytes(),old)
        hashes[key] = digest(entry)
    n_old = len(set(results)&set(old))
    progress = dict(stage=80,plan_sha256=plan_hash,completed_cases=len(results),expected_cases=len(cases),
                    complete=len(results)==len(cases),reused_cases=n_old,fresh_cases=len(results)-n_old,
                    counts_by_seed={str(k):sum(c['key'] in results for c in cases if c['seed']==k) for k in SEEDS},
                    counts_by_trial={str(t):sum(c['key'] in results for c in cases if c['trial']==t) for t in TRIALS})
    if not progress['complete']:
        check(not require_complete, f'Partial stage80 panel: {len(results)}/{len(cases)}')
        return progress
    check(n_old==60 and len(results)-n_old==240, 'Incorrect reuse counts')
    groups,pairs,reference = summarize(cases,inputs,results,TRIALS)
    image_counts = per_image_counts(cases,results)
    for s in groups:
        for field in ('tokens','masked','masked_correct','unmasked_errors','before','after','repaired','spoiled'):
            check(sum(g[field] for g in groups[s].values())==sum(g[field] for g in image_counts[s]),
                  'Aggregate mismatch '+field)
    result = dict(**progress,all_checks_passed=reference['changed_ids']==0,
                  audit_sha256=digest(Path(__file__).read_bytes()),helper_sha256=digest(HELPER.read_bytes()),
                  stage79_plan_sha256=plan['stage79_plan_sha256'],stage79_audit_sha256=plan['stage79_audit_sha256'],
                  source_audits=PINS,case_sha256=hashes,groups=groups,seed_pairs=pairs,
                  per_image_counts=image_counts,historical_baseline=reference,
                  distinct_receptions=len(inputs),positions_compared=256*len(results),unmasked_edits=0,
                  model_calls_by_auditor=0,paper_baseline_ready=False,
                  definitions='TER_af = masked matches / all positions. Residual TER = all final mismatches / all positions. Pair changes compare first seed to second at fixed reception.',
                  limitations='Ten development images. Five physical trials per image and SNR, each shared by three seeds. Trial 1 reuses all 60 stage79 cases. Same trial number does not imply common noise across SNRs.')
    output = RUN/'stage80_token_audit.json'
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
        raise SystemExit('Original-seed IDs differ from stage62. See audit for discrepancies.')
