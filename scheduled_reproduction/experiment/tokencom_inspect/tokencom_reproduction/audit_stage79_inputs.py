"""Recount stage79 token outcomes without the generation runner or model.

Run with --check-inputs for the locked source inventory. The default command
validates every committed receipt and prints progress. Only a complete panel
writes stage79_token_audit.json. --require-complete also fails on partial runs.
"""
import argparse
from hashlib import sha256
from io import BytesIO
from itertools import combinations, product
import json
from pathlib import Path

import numpy as np

RUN = Path(__file__).resolve().parent / 'runs'
SEEDS = (20261124, 20261125, 20261126)
SNR = {6.0: 0, 8.0: 4}
ARM = 'receiver_crc_with_cmi'
PINS = {
    'stage61_matched_padded_recovery_plan.json': 'b7bf8a3c94c9a7fd7f0fe341ed69a6c09fd2f5cd19bb780b0759dd9fdafa24e9',
    'stage61_matched_padded_input_audit.json': '26cb75b9e3bb79a56ec3148a5184bdc4a884f039a77e85dcec31d3bb8583c76b',
    'stage62_matched_recovery_audit.json': 'c43928646826dad4a0a564dbdb6ac633272cf0607a6fc820d94d3273b12781ed',
}
COUNTS = ('masked','before','after','repaired','spoiled','masked_correct')


def check(condition, message):
    if not condition:
        raise ValueError(message)


def digest(data):
    return sha256(data).hexdigest()


def verified(path, expected):
    value = path.read_bytes()
    check(digest(value)==expected, f'File digest mismatch: {path.name}')
    return value


def unique(pairs):
    check(len(dict(pairs))==len(pairs),'Duplicate key in JSON')
    return dict(pairs)


def decode(blob):
    return json.loads(blob,object_pairs_hook=unique)


def tokens(values):
    check(values.shape==(256,) and values.dtype.kind in 'iu', 'Require 256 integer tokens')
    result = tuple(values.tolist())
    check(all(0<=v<1024 for v in result),'Token outside the 1024-entry codebook')
    return result


def recount(tx, rx, mask, generated):
    """Use Python position comparisons, including errors outside the CRC mask."""
    check(len(tx)==len(rx)==len(mask)==len(generated)==256, 'Length mismatch')
    result = dict.fromkeys((*COUNTS,'unmasked_errors','changed_ids'),0)
    for i,(truth,original,flag,final) in enumerate(zip(tx,rx,mask,generated)):
        if not flag:
            check(original==final,f'Changed an unmasked ID at {i}')
        was_wrong = original!=truth
        now_wrong = final!=truth
        result['masked'] += int(flag)
        result['before'] += int(was_wrong)
        result['after'] += int(now_wrong)
        result['repaired'] += int(was_wrong and not now_wrong)
        result['spoiled'] += int(not was_wrong and now_wrong)
        result['masked_correct'] += int(flag and not now_wrong)
        result['unmasked_errors'] += int(not flag and now_wrong)
        result['changed_ids'] += int(original!=final)
    check(result['after']==result['before']-result['repaired']+result['spoiled'], 'Broken repair count')
    check(result['after']==result['masked']-result['masked_correct']+result['unmasked_errors'], 'Broken mask count')
    result['ter_af'] = result['masked_correct']/256
    result['residual_ter'] = result['after']/256
    return result


def panel(plan, stage=79):
    check(stage in (79,80),'Unknown stage')
    trials = [1] if stage==79 else list(range(5))
    expected = set(product(SNR,range(10),trials,SEEDS))
    check(plan['stage']==stage and plan['path']==ARM and plan['class_mode']==1 and
          plan['seeds']==list(SEEDS) and plan['snr_db']==list(SNR) and
          plan['images']==10 and plan['trials']==trials and plan['expected_cases']==len(expected) and
          type(plan['shards']) is int and 1<=plan['shards']<=10 and
          (stage!=79 or plan['shards']==2), 'Unexpected experiment')
    seen = set()
    keys = set()
    for c in plan['cases']:
        s,i,t,k = c['snr_db'],c['image_index'],c['trial'],c['seed']
        check(type(s) in (int,float) and type(i) is int and type(k) is int and
              type(t) is int, 'Invalid source coordinate')
        check((s,i,t,k) in expected and (s,i,t,k) not in seen, 'Duplicate or unexpected coordinate')
        seen.add((s,i,t,k))
        check(c['stem']==f'snr{SNR[s]}_image{i:02d}_trial{t}', 'Coordinate does not match source stem')
        key = c['key']
        check(key==f"{c['stem']}_seed{k}" and key.lower() not in keys, 'Invalid or duplicate key')
        keys.add(key.lower())
    check(seen==expected,'Require two SNRs, all ten images, and all three seeds')
    return plan['cases']


def inventory(trials=(1,)):
    base,phy,history = [decode(verified(RUN/name,h)) for name,h in PINS.items()]
    check(base['generation_seed']==SEEDS[0] and all(base['snr_db'][i]==s for s,i in SNR.items()),
          'Historical seed or SNR index mismatch')
    for audit in (phy,history):
        check(audit['all_checks_passed'] is True and audit['complete'] is True and
              audit['plan_sha256']==PINS['stage61_matched_padded_recovery_plan.json'], 'Bad historical inventory')
    check(history['input_audit_sha256']==PINS['stage61_matched_padded_input_audit.json'],'Wrong historical inputs')
    name = 'stage26_official_demo_tokens.npz'
    original = verified(RUN/name,base['input_sha256']['runs/'+name])
    with np.load(BytesIO(original),allow_pickle=False) as data:
        official = data['tokens']
        images = decode(data['metadata'].item())['rows']
    check(official.shape==(10,256) and len(images)==10,'Invalid official tokens')
    result = {}
    for s,j in SNR.items():
        for i,t in product(range(10),trials):
            stem = f'snr{j}_image{i:02d}_trial{t}'
            source = RUN/'stage61_matched_padded_inputs'/(stem+'.npz')
            prior = RUN/'stage62_matched_recovery'/(stem+'.json')
            receipt = decode(verified(prior, history['case_sha256'][prior.name]))
            check(receipt['source_phy_sha256']==phy['case_sha256'][source.name] and
                  receipt['source_sha256']==images[i]['image_sha256'] and
                  receipt['lock_sha256']==history['lock_sha256'],stem)
            check((receipt['snr_index'],receipt['snr_db'],receipt['image_index'],receipt['trial'])==(j,s,i,t),stem)
            source_data = verified(source,receipt['source_phy_sha256'])
            with np.load(BytesIO(source_data),allow_pickle=False) as f:
                check((f['snr_db'].item(),f['image_index'].item(),f['trial'].item())==(s,i,t),stem)
                check(f['plan_sha256'].item()==phy['plan_sha256'] and f['lock_sha256'].item()==phy['lock_sha256']
                      and f['source_image_sha256'].item()==receipt['source_sha256'],stem)
                tx,rx = tokens(f['transmitted']),tokens(f['received'])
                mask = f['crc_token_mask']
                check(mask.shape==(256,) and mask.dtype==bool and tokens(official[i])==tx,stem)
                mask = tuple(mask.tolist())
            previous = verified(prior.with_suffix('.npz'),receipt['latent_sha256'])
            with np.load(BytesIO(previous),allow_pickle=False) as f:
                check(tokens(f['direct'])==rx and tokens(f['ideal_correct_tokens'])==tx,stem)
                reference = tokens(f[ARM])
            counts = recount(tx,rx,mask,reference)
            check(counts['masked']==receipt['masked_tokens']['receiver_crc'],stem)
            for arm,field in [('direct','before'),(ARM,'after')]:
                stat, = [r for r in receipt['rows'] if r['path']==arm]
                check(stat['correct_tokens']==256-counts[field] and stat['whole_image_ter']==counts[field]/256, stem)
            result[stem] = dict(tx=tx,rx=rx,mask=mask,reference=reference,
                                phy_sha256=receipt['source_phy_sha256'],reference_ids_sha256=receipt['latent_sha256'],
                                reference_sha256=history['case_sha256'][prior.name],image_sha256=receipt['source_sha256'])
    return result


def verify_identity(plan, inputs, runner='run_stage79_multiseed.py'):
    baseline = 'stage61_matched_padded_recovery_plan.json'
    base = decode(verified(RUN/baseline,PINS[baseline]))
    check(plan['generation_parameters']==base['generation_parameters'],'Generation controls differ')
    check(plan['source_sha256'][baseline]==PINS[baseline],'Historical plan mismatch')
    check(plan['source_sha256']['stage26_official_demo_tokens.npz']==
          base['input_sha256']['runs/stage26_official_demo_tokens.npz'],'Official token source mismatch')
    verified(RUN.parent/runner,plan['runner_sha256'])
    for c in plan['cases']:
        src = inputs[c['stem']]
        for k in ('phy_sha256','reference_sha256','reference_ids_sha256','image_sha256'):
            check(c[k]==src[k],f"{c['key']}: mismatched {k}")


def verify_case(case, plan_hash, source, receipt, array, shard=None):
    key = case['key']
    check(receipt['key']==key and receipt['plan_sha256']==plan_hash, 'Receipt or plan mismatch '+key)
    check(receipt['array_sha256']==digest(array), 'Array digest '+key)
    check(all(receipt[field]==v for field,v in case.items()),'Receipt coordinate '+key)
    if shard is None:
        shard = case['image_index']%2
    check(receipt['shard']==shard and type(receipt['steps']) is int and
          0<=receipt['steps']<=32, 'Worker or step count '+key)
    with np.load(BytesIO(array),allow_pickle=False) as f:
        check(f.files==['ids'], 'Missing or duplicate ID array '+key)
        ids = f['ids']
        check(ids.dtype==np.dtype('<i4'), 'Require little-endian int32 '+key)
        generated = tokens(ids)
        check(receipt['ids_sha256']==digest(ids.tobytes()),'ID digest '+key)
    stats = recount(source['tx'],source['rx'],source['mask'],generated)
    stats['changed_vs_historical'] = sum(a!=b for a,b in zip(generated,source['reference'],strict=True))
    for name in (*COUNTS,'unmasked_errors','changed_vs_historical'):
        check(type(receipt[name]) is int and stats[name]==receipt[name], 'Mismatched '+name+' for '+key)
    check(type(receipt['ter_af']) in (float,int) and stats['ter_af']==receipt['ter_af'],'TER_af '+key)
    return generated, stats


def aggregate(rows, frames=10):
    check(len(rows)==frames,'Incomplete seed group')
    r = {k:sum(v[k] for v in rows) for k in (*COUNTS,'unmasked_errors','changed_ids')}
    n = 256*len(rows)
    return dict(**r, frames=len(rows), tokens=n, net_repaired=r['repaired']-r['spoiled'],
                ter_af=r['masked_correct']/n, residual_ter=r['after']/n, direct_ter=r['before']/n,
                masked_accuracy=r['masked_correct']/r['masked'] if r['masked'] else None,
                improved_frames=sum(v['after']<v['before'] for v in rows),
                worsened_frames=sum(v['after']>v['before'] for v in rows))


def compare(triples):
    totals = dict(frames=0,tokens=0,masked=0,changed_ids=0,changed_frames=0,changed_correctness=0,
                  both_wrong_different=0,newly_correct=0,newly_wrong=0)
    for source,left,right in triples:
        totals['frames'] += 1
        changed = 0
        for tx,m,a,b in zip(source['tx'],source['mask'],left,right,strict=True):
            totals['tokens'] += 1
            totals['masked'] += int(m)
            if a!=b:
                check(m,'Seed comparison changed unmasked ID')
                changed += 1
                totals['newly_correct'] += int(b==tx)
                totals['newly_wrong'] += int(a==tx)
                totals['both_wrong_different'] += int(a!=tx and b!=tx)
        totals['changed_ids'] += changed
        totals['changed_frames'] += int(changed>0)
    totals['changed_correctness'] = totals['newly_correct']+totals['newly_wrong']
    check(totals['changed_correctness']+totals['both_wrong_different']==totals['changed_ids'],'Bad pair counts')
    totals['changed_fraction_of_mask'] = totals['changed_ids']/totals['masked'] if totals['masked'] else None
    return totals


def summarize(cases, inputs, results, trials=(1,)):
    groups,pairs = {},{}
    index = {(c['snr_db'],c['image_index'],c['trial'],c['seed']):c for c in cases}
    coordinates = list(product(range(10),trials))
    mismatches = {}
    for s in SNR:
        label = str(s)
        groups[label],pairs[label] = {},{}
        for seed in SEEDS:
            r = [results[index[s,i,t,seed]['key']][1] for i,t in coordinates]
            groups[label][str(seed)] = aggregate(r,len(coordinates))
        for a,b in combinations(SEEDS,2):
            comparisons = []
            for i,t in coordinates:
                left,right = index[s,i,t,a],index[s,i,t,b]
                check(left['stem']==right['stem'],'Source not shared')
                src = inputs[left['stem']]
                comparisons.append((src,results[left['key']][0],results[right['key']][0]))
            diff = compare(comparisons)
            first,last = groups[label][str(a)],groups[label][str(b)]
            check(diff['masked']==first['masked']==last['masked'] and first['before']==last['before']
                  and first['after']-last['after']==diff['newly_correct']-diff['newly_wrong'],'Seed pairing')
            pairs[label][f'{a}_vs_{b}'] = diff
        for i,t in coordinates:
            c = index[s,i,t,SEEDS[0]]
            expected = inputs[c['stem']]['reference']
            actual = results[c['key']][0]
            changed = sum(x!=y for x,y in zip(expected,actual,strict=True))
            if changed:
                mismatches[c['stem']] = changed
    baseline = dict(seed=SEEDS[0],path=ARM,frames=len(inputs),exact_frames=len(inputs)-len(mismatches),
                    changed_ids=sum(mismatches.values()),mismatches=mismatches)
    return groups,pairs,baseline


def audit(check_inputs=False, require_complete=False):
    inputs = inventory()
    plan_path = RUN/'stage79_plan.json'
    if check_inputs and not plan_path.is_file():
        return dict(source_receptions=len(inputs),plan_available=False)
    raw = plan_path.read_bytes()
    plan_hash = digest(raw)
    plan = decode(raw)
    cases = panel(plan)
    verify_identity(plan,inputs)
    if check_inputs:
        return dict(source_receptions=len(inputs),plan_available=True,planned=len(cases),plan_sha256=plan_hash)
    folder = RUN/'stage79_cases'
    names = {c['key'] for c in cases}
    for path in folder.glob('*'):
        if path.suffix in ('.json','.npz') and '.partial.' not in path.name:
            check(path.stem in names,'Unexpected receipt or array: '+path.name)
    verified_rows,hashes = {},{}
    for c in cases:
        key = c['key']
        path = folder/(key+'.json')
        if not path.is_file():
            continue  # The JSON is the commit marker. A pending NPZ alone cannot count.
        entry = path.read_bytes()
        verified_rows[key] = verify_case(c,plan_hash,inputs[c['stem']],decode(entry),path.with_suffix('.npz').read_bytes())
        hashes[key] = digest(entry)
    progress = dict(stage=79,complete=len(verified_rows)==len(cases),completed_cases=len(verified_rows),
                    expected_cases=len(cases),plan_sha256=plan_hash,
                    counts_by_seed={str(k):sum(c['key'] in verified_rows for c in cases if c['seed']==k) for k in SEEDS})
    if not progress['complete']:
        check(not require_complete,f'Partial stage79 panel: {len(verified_rows)}/{len(cases)}')
        return progress
    groups,pairs,history = summarize(cases,inputs,verified_rows)
    result = dict(**progress, all_checks_passed=history['changed_ids']==0,
                  audit_sha256=digest(Path(__file__).read_bytes()),source_audits=PINS,
                  case_sha256=hashes, historical_baseline=history, groups=groups,seed_pairs=pairs,
                  distinct_receptions=len(inputs),positions_compared=256*len(verified_rows),
                  public_counts_only=True,unmasked_edits=0,model_calls_by_auditor=0,paper_baseline_ready=False,
                  definitions='TER_af = final matches within CRC mask / all positions. Residual TER = all final mismatches / all positions. Pair changes use the same reception and compare first seed to second.',
                  limitations='Ten development images, trial 1 at each SNR. Three seeds share each reception. Counts verify stored IDs and coordinates, not model execution, image quality or generalization.')
    target = RUN/'stage79_token_audit.json'
    content = (json.dumps(result,indent=2,sort_keys=True,allow_nan=False)+'\n').encode()
    if target.exists():
        check(target.read_bytes()==content, 'Existing audit differs, preserving previous result')
    else:
        with target.open('xb') as out:
            out.write(content)
    return {k:v for k,v in result.items() if k not in ('case_sha256','groups','seed_pairs')}


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--check-inputs',action='store_true')
    parser.add_argument('--require-complete',action='store_true')
    report = audit(**vars(parser.parse_args()))
    print(json.dumps(report,indent=2))
    if report.get('all_checks_passed') is False:
        raise SystemExit('Original-seed IDs differ from stage62. See audit for discrepancies.')
