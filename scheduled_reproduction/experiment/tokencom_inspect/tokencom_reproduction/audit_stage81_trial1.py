"""Verify only the balanced trial=1 subset of stage81, without writing to the full panel."""
from pathlib import Path
from collections import Counter
import audit_stage81_inputs as a
import score_stage81 as s
from run_stage79_multiseed import RUN, save, check, read, sha


def publish(p,obj):
    if not p.exists():save(p,obj)
    check(read(p)==obj,'existing audit differs')


def audit(tokens_only=False):
    digest=sha(RUN/'stage81_plan.json')
    check(digest==a.PLAN81_HASH,'plan')
    plan=read(RUN/'stage81_plan.json')
    with_class=a.inventory(a.TRIALS)
    inputs=a.controls(with_class)
    old,previous=a.verify_stage80(with_class)
    a.verify_published(old['cases'],with_class,previous)
    cases=a.check_plan(plan,old)
    a.verify_identity(plan,inputs,'run_stage81_multiseed.py')
    case_hashes={}
    fresh={}
    subset=[]
    dropped=0
    for j,c in enumerate(cases):
        if c['trial']!=1:continue
        subset.append(c)
        k=c['key']
        rec=RUN/'stage81_cases'/(k+'.json')
        row=read(rec)
        fresh[k]=a.verify_new(j,c,digest,inputs[c['stem']],row,rec.with_suffix('.npz').read_bytes())
        case_hashes[k]=sha(rec)
        dropped+=row['dropped_steps']
        if c['seed']==20261124:check(row['changed_vs_historical']==0,'archive')
    probes=sum(a.probe_case(c) for c in subset)
    check(Counter((c['snr_db'],c['seed']) for c in subset)==Counter(
           {(snr,seed):10 for snr in (6,8) for seed in plan['seeds']}) and probes==2,'trial1 grid')
    receipt=dict(stage=81,trials=[1],subset_only=True,plan_sha256=digest,case_sha256=case_hashes,
          all_checks_passed=True,expected_cases=60,distinct_receptions=20,unmasked_edits=0,
          class_pairs_without_to_with=a.paired_counts(subset,inputs,fresh,previous),
          placeholder_probes=probes,dropped_steps=dropped,
          historical_frames=20,matched_historical_ids=5120,auditor_sha256=sha(Path(__file__)))
    publish(RUN/'stage81_trial1_token_audit.json',receipt)
    print('Verified all 60 trial 1 token outputs, 20 historical controls and 2 placeholder probes')
    if tokens_only:return
    loc=s.Locations(81)
    ordered,histories,files,identity=s.prepare(loc)
    check(ordered==cases and s.load(loc.score_lock)==identity,'score protocol')
    scorer=s.Scorer(loc,files,True)
    hashes={}
    controls={}
    for c in subset:
        stem,k=c['stem'],c['key']
        hist=histories[stem]
        ids,receipt_sha=s.read_generated(loc,c,identity,hist)
        check(receipt_sha==case_hashes[k],'generation changed')
        if stem not in controls:controls[stem]=s.controls_for(hist,identity['path'],scorer)
        out=s.score_row(c,identity,hist,controls[stem],ids,receipt_sha,scorer)
        dest=loc.scores/(k+'.json')
        check(read(dest)==out,'score changed')
        hashes[dest.name]=sha(dest)
    check(len(controls)==20 and len(hashes)==60,'scores')
    deltas=[abs(v) for row in controls.values() for values in row.values() for v in values['absolute_drift'].values()]
    q=dict(stage=81,trials=[1],subset_only=True,complete=True,plan_sha256=digest,cases=len(subset),
           score_lock_sha256=sha(loc.score_lock),source_receptions=len(controls),case_sha256=hashes,
           stage62_seed_exact_ids=20,unique_scores=len(scorer.entries),max_absolute_drift=max(deltas))
    publish(RUN/'stage81_trial1_score_summary.json',q)
    print('Verified all 60 matched trial 1 score records',max(deltas))


if __name__=='__main__':
    import argparse
    cli=argparse.ArgumentParser()
    cli.add_argument('--tokens-only',action='store_true')
    audit(cli.parse_args().tokens_only)
