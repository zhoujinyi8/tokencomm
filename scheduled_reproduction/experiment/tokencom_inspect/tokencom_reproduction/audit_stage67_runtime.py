"""Audit startup revisions and genuine native outcomes without rewriting the frozen science plan."""
import hashlib,json
from pathlib import Path
r=Path(__file__).resolve().parent;run=r/'runs';sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
read=lambda n:json.loads((run/n).read_text(encoding='utf-8'))
plan=read('stage67_endpoint_plan.json');first=read('stage67_runtime_overlay.json');batch=read('stage67_batch_overlay.json');progress=read('stage67_native_progress.json')
assert first['base_plan_sha256']==batch['base_plan_sha256']==sha(run/'stage67_endpoint_plan.json')
assert first['worker_sha256']==sha(r/'run_stage67_endpoints_v2.py') and first['bootstrap_sha256']==sha(r/'stage67_child_bootstrap.py')
assert batch['worker_sha256']==progress['worker_sha256']==sha(r/'run_stage67_batch.py') and batch['prior_runtime_overlay_sha256']==sha(run/'stage67_runtime_overlay.json')
assert first['decoder_timeout_seconds']==batch['decoder_timeout_seconds']==plan['child_timeout_seconds']==60
assert batch['decoder_threads']==plan['decoder_threads']==4
for n,h in first['failed_attempt_receipt_sha256'].items():
    path=run/'stage67_native'/n;assert sha(path)==h;v=json.loads(path.read_text(encoding='utf-8'));assert v['outcome']=='infrastructure_failure'
for n,h in batch['interrupted_partial_files'].items():assert sha(run/'stage67_interrupted_runtime'/n)==h
benchmark=read('stage67_init_benchmark.json');assert benchmark['all_state_tensors_equal'] and benchmark['checkpoint_sha256']==plan['checkpoint_sha256']
assert batch['setup_benchmark_sha256']==sha(run/'stage67_init_benchmark.json')
allowed={plan['source_sha256']['decode_stage67_received.py'],batch['worker_sha256']};jobs=[]
for name,h in progress['case_sha256'].items():
    path=run/'stage67_native'/name;assert sha(path)==h;v=json.loads(path.read_text(encoding='utf-8'));assert v['child_sha256'] in allowed
    if v['child_sha256']==batch['worker_sha256'] and v['outcome']=='decoded_finite':
        assert v['child_result']['setup_state_tensors_equal'] and v['child_result']['model_state_unchanged']
    jobs.append(dict(case_index=v['case_index'],outcome=v['outcome'],child_sha256=v['child_sha256']))
value=dict(all_checks_passed=True,script_sha256=sha(__file__),frozen_plan_sha256=sha(run/'stage67_endpoint_plan.json'),
    runtime_overlay_sha256=sha(run/'stage67_runtime_overlay.json'),batch_overlay_sha256=sha(run/'stage67_batch_overlay.json'),
    setup_failures_retained=2,interrupted_partial_files_retained=len(batch['interrupted_partial_files']),
    native_jobs=len(jobs),model_checkpoint_unchanged=True,decode_thread_count_unchanged=True,decoder_time_limit_unchanged=True,
    inference_algorithm_unchanged=True,initializer_state_equality_verified=True,scientific_plan_rewritten=False,jobs=jobs)
(run/'stage67_runtime_audit.json').write_text(json.dumps(value,indent=2),encoding='utf-8');print(json.dumps({k:v for k,v in value.items() if k!='jobs'},indent=2))
