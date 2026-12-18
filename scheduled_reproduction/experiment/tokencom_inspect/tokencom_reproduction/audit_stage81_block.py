"""Audit one complete physical trial from the locked stage81 experiment.

Use --trial 0, 2, 3 or 4, optionally with --tokens-only. Trial 1 is strictly
read-only and requires the original trial-1 receipts. Scoring verifies existing
records and caches only. Missing records never trigger generation or scoring.
"""
import argparse
import os
from itertools import product
from pathlib import Path

os.environ['OPENBLAS_NUM_THREADS'] = '1'

import audit_stage81_inputs as a
from run_stage79_multiseed import RUN, check, save, sha


def select_trial(cases, trial):
    """Retain global positions for the original seed-to-shard assignment."""
    check(type(trial) is int and trial in a.TRIALS, 'Expected a trial in 0..4')
    selected = [(i,c) for i,c in enumerate(cases) if c['trial']==trial]
    coords = {(c['snr_db'],c['image_index'],c['seed']) for _,c in selected}
    check(len(selected)==60 and coords==set(product(a.SNR,range(10),a.SEEDS)),
          'Missing or duplicated trial coordinates')
    check(len({c['key'] for _,c in selected})==60 and len({c['stem'] for _,c in selected})==20,
          'Expected 60 unique cases and 20 physical receptions')
    return selected


def publish(path, data, readonly):
    if not readonly and not path.exists():
        save(path,data)
    check(a.decode(path.read_bytes())==data, f'Existing receipt differs: {path.name}')


def token_receipt(cases, trial, inputs, previous):
    selected = select_trial(cases, trial)
    hashes, fresh = {}, {}
    dropped = matched = probes = 0
    for index,c in selected:
        key = c['key']
        path = RUN/'stage81_cases'/(key+'.json')
        raw = path.read_bytes()
        row = a.decode(raw)
        fresh[key] = a.verify_new(index,c,a.PLAN81_HASH,inputs[c['stem']],row,path.with_suffix('.npz').read_bytes())
        hashes[key] = a.digest(raw)
        dropped += row['dropped_steps']
        probes += int(row['probe_999_exact'] is True)
        if c['seed']==a.SEEDS[0]:
            check(fresh[key][1]['changed_vs_historical']==0, 'Historical control '+key)
            matched += 1
    check(matched==20 and probes==(2 if trial==1 else 0),'Historical or placeholder coverage')
    subset = [c for _,c in selected]
    auditor = Path(__file__)
    if trial==1:
        auditor = auditor.with_name('audit_stage81_trial1.py')
    return dict(stage=81,trials=[trial],subset_only=True,plan_sha256=a.PLAN81_HASH,case_sha256=hashes,
                all_checks_passed=True,expected_cases=len(selected),distinct_receptions=20,unmasked_edits=0,
                class_pairs_without_to_with=a.paired_counts(subset,inputs,fresh,previous),
                placeholder_probes=probes,dropped_steps=dropped,historical_frames=matched,
                matched_historical_ids=matched*256,auditor_sha256=sha(auditor))


def score_receipt(cases, trial, tokens):
    import score_stage81 as s

    selected = select_trial(cases,trial)
    loc = s.Locations(81)
    ordered,histories,files,identity = s.prepare(loc)
    check(ordered==cases and identity['path']==a.ARM and identity['plan_sha256']==a.PLAN81_HASH,
          'Unexpected scoring protocol')
    lock = loc.score_lock.read_bytes()
    check(a.decode(lock)==identity,'Score lock mismatch')
    scorer = s.Scorer(loc,files,verify_only=True)
    hashes, controls = {}, {}
    for _,c in selected:
        stem,key = c['stem'],c['key']
        hist = histories[stem]
        ids,receipt_sha = s.read_generated(loc,c,identity,hist)
        check(receipt_sha==tokens['case_sha256'][key],'Generation changed '+key)
        if stem not in controls:
            controls[stem] = s.controls_for(hist,identity['path'],scorer)
        expected = s.score_row(c,identity,hist,controls[stem],ids,receipt_sha,scorer)
        path = loc.scores/(key+'.json')
        raw = path.read_bytes()
        check(a.decode(raw)==expected,'Score changed '+key)
        hashes[path.name] = a.digest(raw)
    check(len(controls)==20 and len(hashes)==60 and loc.score_lock.read_bytes()==lock,'Score coverage or lock')
    drift = max(abs(v) for row in controls.values() for ctrl in row.values()
                for v in ctrl['absolute_drift'].values())
    return dict(stage=81,trials=[trial],subset_only=True,complete=True,plan_sha256=a.PLAN81_HASH,
                cases=len(selected),score_lock_sha256=a.digest(lock),source_receptions=len(controls),
                case_sha256=hashes,stage62_seed_exact_ids=tokens['historical_frames'],
                unique_scores=len(scorer.entries),max_absolute_drift=drift)


def audit(trial,tokens_only=False):
    plan = a.decode(a.verified(RUN/'stage81_plan.json',a.PLAN81_HASH))
    with_class = a.inventory(a.TRIALS)
    inputs = a.controls(with_class)
    old,previous = a.verify_stage80(with_class)
    a.verify_published(old['cases'],with_class,previous)
    cases = a.check_plan(plan,old)
    a.verify_identity(plan,inputs,'run_stage81_multiseed.py')
    tokens = token_receipt(cases,trial,inputs,previous)
    prefix = f'stage81_trial{trial}'
    publish(RUN/(prefix+'_token_audit.json'),tokens,readonly=trial==1)
    print(f"Trial {trial}: verified 60 outputs, 20 historical controls, "
          f"{tokens['placeholder_probes']} placeholder probes and {tokens['dropped_steps']} dropped steps.")
    if not tokens_only:
        scores = score_receipt(cases,trial,tokens)
        publish(RUN/(prefix+'_score_summary.json'),scores,readonly=trial==1)
        print(f"Verified 60 score records. Maximum absolute drift {scores['max_absolute_drift']:.8g}")


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--trial',type=int,choices=a.TRIALS,required=True)
    parser.add_argument('--tokens-only',action='store_true')
    audit(**vars(parser.parse_args()))
