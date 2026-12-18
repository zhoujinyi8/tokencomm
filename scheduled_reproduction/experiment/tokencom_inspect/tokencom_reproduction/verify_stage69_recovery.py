"""Reconcile rebuilt artifacts against the archived grid without changing any previous receipts."""
import json
import shutil
from pathlib import Path
from cheng_runtime import sha

root = Path(__file__).resolve().parent
replica = root.parent/'stage69_rebuild'
run = root/'runs'
plan = json.loads((run/'stage69_recovery_plan.json').read_bytes())
original = run/'stage66_rate_grid.json'
assert sha(original)==plan['source_grid_sha256']
old = json.loads(original.read_bytes())
replay = json.loads((replica/'runs/stage66_rate_grid.json').read_bytes())
assert old['plan_sha256']==replay['plan_sha256']==plan['plan_sha256']
assert old['script_sha256']==replay['script_sha256']==plan['original_worker_sha256']
results = []
for new in replay['arms']:
    ref = next(a for a in old['arms'] if a['arm_id']==new['arm_id'])
    assert new['complete'] and new['checkpoint_path']==ref['checkpoint_path']
    path = replica/new['checkpoint_path']
    target = root/new['checkpoint_path']
    got = sha(path)
    assert got==new['checkpoint_sha256']
    history = sum(a==b for a,b in zip(new['history'],ref['history']))
    streams = sum(sha(replica/a['container_path'])==a['container_sha256']==b['container_sha256']==sha(root/b['container_path'])
                  for a,b in zip(new['calibration_cases'],ref['calibration_cases']))
    pixels = sum(a['decoded_pixel_sha256']==b['decoded_pixel_sha256'] for a,b in zip(new['calibration_cases'],ref['calibration_cases']))
    exact = (got==ref['checkpoint_sha256']==plan['checkpoint_targets'][new['arm_id']] and
             history==100 and streams==pixels==10 and new==ref)
    if exact and not target.exists():
        temp = target.with_suffix('.stage69.tmp')
        with temp.open('xb') as out, path.open('rb') as inp:
            shutil.copyfileobj(inp,out)
        assert sha(temp)==got
        temp.rename(target)
    results.append(dict(arm_id=new['arm_id'],matching_steps=history,matching_containers=streams,matching_pixels=pixels,
                        actual_sha256=got,expected_sha256=ref['checkpoint_sha256'],full_record_equal=new==ref,
                        verified_in_original_location=exact and sha(target)==got))
receipt = dict(arms=results,all_three_reproduced=len(results)==3 and all(a['verified_in_original_location'] for a in results),
               selected_arm_restored=any(a['arm_id']=='lambda_00015' and a['verified_in_original_location'] for a in results),
               historical_grid_unchanged=sha(original)==plan['source_grid_sha256'],recovery_plan_sha256=sha(run/'stage69_recovery_plan.json'),
               audit_code_sha256=sha(__file__),retrained_from_stock=True,holdout_tuning=False)
(run/'stage69_recovery_audit.json').write_text(json.dumps(receipt,indent=2),encoding='utf-8')
print(json.dumps(receipt,indent=2))
