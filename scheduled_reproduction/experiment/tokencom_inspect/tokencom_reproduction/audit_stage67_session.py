"""Publication evidence and immutable predecessor checks for the completed receiver-outcome study."""
import hashlib,json
from pathlib import Path
from datetime import datetime,timezone
r=Path(__file__).resolve().parent;run=r/'runs';sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
read=lambda n:json.loads((run/n).read_text(encoding='utf-8'))
plan=read('stage67_endpoint_plan.json');audit=read('stage67_endpoint_audit.json');runtime=read('stage67_runtime_audit.json');replay=read('stage67_replication_audit.json');metadata=read('stage67_metadata_audit.json')
assert audit['all_checks_passed'] and audit['complete'] and audit['outcome_rows']==300 and len(audit['positive_controls'])==2
assert audit['script_sha256']==sha(r/'audit_stage67_endpoints.py') and audit['metrics_sha256']==sha(run/'stage67_endpoint_metrics.json')
assert runtime['all_checks_passed'] and runtime['native_jobs']==52 and runtime['script_sha256']==sha(r/'audit_stage67_runtime.py')
assert replay['all_checks_passed'] and replay['complete'] and replay['jobs']==52 and replay['script_sha256']==sha(r/'audit_stage67_replay.py')
for index in plan['positive_control_indices']:
    control=next(v for v in replay['rows'] if v['case_index']==index)
    assert control['outcome_equal'] and control['pixel_hash_equal'] is True
assert metadata['all_checks_passed'] and metadata['cases']==12 and metadata['script_sha256']==sha(r/'audit_stage67_metadata.py')
header=read('stage67_header_arq_audit.json');assert header['all_checks_passed'] and header['frames_verified']==300 and header['script_sha256']==sha(r/'audit_stage67_header_arq.py')
assert header['ledger_sha256']==sha(run/'stage67_header_arq_ledger.json') and header['summary_sha256']==sha(run/'stage67_header_arq_summary.json')
tail=read('stage67_tail_audit.json');assert tail['all_checks_passed'] and tail['script_sha256']==sha(r/'audit_stage67_stream_tail.py')
assert tail['result_sha256']==sha(run/'stage67_tail_probe.json')
for n,h in plan['historical_evidence_sha256'].items():assert sha(run/n)==h
assert sha(r/plan['checkpoint_path'])==plan['checkpoint_sha256']
contracts=read('stage67_contracts.json');assert contracts['passed']==11 and contracts['failed']==0 and contracts['total_pure_checks']==71
assert contracts['helper_sha256']==sha(r/'cheng_endpoint_policy.py') and contracts['test_sha256']==sha(r/'test_cheng_endpoint_policy.py')
receipts=['stage67_endpoint_plan.json','stage67_contracts.json','stage67_runtime_overlay.json','stage67_batch_overlay.json','stage67_init_benchmark.json',
    'stage67_native_progress.json','stage67_endpoint_metrics.json','stage67_endpoint_audit.json','stage67_runtime_audit.json',
    'stage67_replication_plan.json','stage67_replay_execution_plan.json','stage67_batch_replay_progress.json','stage67_replication_audit.json',
    'stage67_metadata_plan.json','stage67_metadata_probe.json','stage67_metadata_audit.json','stage67_remote_source_check.json',
    'stage67_header_arq_plan.json','stage67_header_arq_summary.json','stage67_header_arq_audit.json',
    'stage67_tail_plan.json','stage67_tail_probe.json','stage67_tail_audit.json']
value=dict(all_checks_passed=True,stage=67,recorded_utc=datetime.now(timezone.utc).isoformat(),script_sha256=sha(__file__),
    source_receipt_sha256={n:sha(run/n) for n in receipts},outcome_rows=300,decoded_outcomes=audit['decoded_outcomes'],erasure_outcomes=audit['erasure_outcomes'],
    per_snr=audit['per_snr'],native_jobs=52,native_outcomes=audit['native_outcomes'],clean_reference_rows=8,positive_controls=audit['positive_controls'],
    replay_jobs=52,replay_outcome_changes=replay['changed_outcomes'],replay_pixel_changes=replay['changed_pixel_hashes'],exact_pixel_replays=replay['exact_pixel_replays'],
    corrupted_stream_reproducibility_passed=replay['changed_outcomes']==0 and replay['changed_pixel_hashes']==0,
    all_finite_decodes_repeat_exactly=replay['all_finite_decodes_repeat_exactly'],setup_failures_retained=2,
    metadata_probe_cases=12,metadata_primary_decoded=metadata['primary_decoded_frames'],metadata_perfect_decoded=metadata['metadata_decoded_frames'],
    header_arq_replayed_frames=300,header_arq_correct_headers=header['header_correct_frames'],header_arq_image_quality_evaluated=False,
    tail_probe_decodes=6,tail_probe_corrupt_suffix_sensitive=tail['groups']['250']['suffix_sensitive'],tail_probe_clean_variants_identical=tail['groups']['251']['all_variants_identical'],
    checkpoint_sha256=plan['checkpoint_sha256'],historical_artifacts_unchanged=len(plan['historical_evidence_sha256']),new_pure_checks=11,total_pure_checks=71,
    no_training=True,no_new_phy=True,no_holdout_reselection=True,no_failure_imputation=True,
    full_resource_equivalence_established=False,paper_dataset_identity_established=False,paper_baseline_ready=False,full_paper_reproduction_complete=False)
(run/'stage67_session_audit.json').write_text(json.dumps(value,indent=2),encoding='utf-8');print(json.dumps({k:v for k,v in value.items() if k!='source_receipt_sha256'},indent=2))
