"""Independent initialized-process replay, exact equality reporting without tolerance relaxation."""
import hashlib,json
from pathlib import Path
import numpy as np
r=Path(__file__).resolve().parent;run=r/'runs';sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
read=lambda n:json.loads((run/n).read_text(encoding='utf-8'))
plan=read('stage67_endpoint_plan.json');execution=read('stage67_replay_execution_plan.json');first_progress=read('stage67_native_progress.json');second_progress=read('stage67_batch_replay_progress.json')
assert first_progress['complete'] and second_progress['complete']
assert execution['comparison_script_sha256']==sha(__file__) and execution['batch_overlay_sha256']==sha(run/'stage67_batch_overlay.json')
assert execution['indices']==plan['native_indices'] and execution['source_sha256']==sha(r/'run_stage67_batch.py')
rows=[]
for index in execution['indices']:
    name=f'case{index:03d}.json';a_path=run/'stage67_native'/name;b_path=run/'stage67_batch_replay'/name
    assert sha(a_path)==first_progress['case_sha256'][name] and sha(b_path)==second_progress['case_sha256'][name]
    a=json.loads(a_path.read_text(encoding='utf-8'));b=json.loads(b_path.read_text(encoding='utf-8'))
    assert a['plan_sha256']==b['plan_sha256']==sha(run/'stage67_endpoint_plan.json') and a['received_sha256']==b['received_sha256']==plan['cases'][index]['received_sha256']
    same=a['outcome']==b['outcome'];pixel_equal=None;error=None;independent=None
    if a['outcome']==b['outcome']=='decoded_finite':
        aa=a['child_result'];bb=b['child_result'];pixel_equal=aa['pixel_sha256']==bb['pixel_sha256']
        with np.load(a_path.with_suffix('.npz')) as x,np.load(b_path.with_suffix('.npz')) as y:error=float(np.max(np.abs(x['pixels']-y['pixels'])))
        independent=aa.get('worker_pid',aa.get('pid'))!=bb.get('worker_pid',bb.get('pid'));assert independent
        assert pixel_equal==(error==0)
    rows.append(dict(case_index=index,first_outcome=a['outcome'],second_outcome=b['outcome'],outcome_equal=same,pixel_hash_equal=pixel_equal,
        max_abs_pixel_difference=error,independent_processes=independent,first_receipt_sha256=sha(a_path),second_receipt_sha256=sha(b_path)))
value=dict(all_checks_passed=True,complete=len(rows)==52,script_sha256=sha(__file__),execution_plan_sha256=sha(run/'stage67_replay_execution_plan.json'),
    original_replication_plan_sha256=sha(run/'stage67_replication_plan.json'),batch_overlay_sha256=sha(run/'stage67_batch_overlay.json'),
    jobs=len(rows),outcomes_equal=sum(v['outcome_equal'] for v in rows),changed_outcomes=sum(not v['outcome_equal'] for v in rows),
    exact_pixel_replays=sum(v['pixel_hash_equal'] is True for v in rows),changed_pixel_hashes=sum(v['pixel_hash_equal'] is False for v in rows),
    all_finite_decodes_repeat_exactly=all(v['pixel_hash_equal'] is not False for v in rows),identity_gate_relaxed=False,rows=rows)
(run/'stage67_replication_audit.json').write_text(json.dumps(value,indent=2),encoding='utf-8');print(json.dumps({k:v for k,v in value.items() if k!='rows'},indent=2))
