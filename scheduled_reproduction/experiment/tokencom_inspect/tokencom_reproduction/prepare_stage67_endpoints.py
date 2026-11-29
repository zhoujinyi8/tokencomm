"""Freeze complete single-pass receiver outcomes before new native/model execution."""
import hashlib,json
from pathlib import Path
from datetime import datetime,timezone
import numpy as np
from cheng_byte_transport import packet_bytes
from cheng_endpoint_policy import header_gate
from test_cheng_endpoint_policy import verify
r=Path(__file__).resolve().parent;run=r/'runs';sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
read=lambda n:json.loads((run/n).read_text(encoding='utf-8'))
session=read('stage66_session_audit.json');assert session['all_checks_passed'] and session['transport_complete']
for n,h in session['source_receipt_sha256'].items():assert sha(run/n)==h
transport=read('stage66_transport_audit.json');tp=read('stage66_transport_plan.json');base=read('stage66_rate_grid_plan.json');grid=read('stage66_rate_grid.json')
arm=next(a for a in grid['arms'] if a['arm_id']==session['selected_arm_id']);assert sha(r/arm['checkpoint_path'])==session['selected_checkpoint_sha256']
target=run/'stage67_received';target.mkdir(exist_ok=True);rows=[]
for name,h in sorted(transport['case_sha256'].items()):
    path=run/'stage66_transport_cases'/name;assert sha(path)==h;frame=json.loads(path.read_text(encoding='utf-8'))
    image=next(v for v in base['calibration_images'] if v['image_index']==frame['image_index'])
    source=next(v for v in tp['streams'] if v['image_index']==frame['image_index']);original=(r/source['container_path']).read_bytes()
    with np.load(path.with_suffix('.npz')) as arrays:received=packet_bytes(arrays['final_single_pass_padded'],len(original))
    out=target/(path.stem+'.ch65');assert not out.exists();out.write_bytes(received);gate=header_gate(received)
    rows.append(dict(case_index=len(rows),image_index=frame['image_index'],trial=frame['trial'],snr_db=frame['snr_db'],snr_index=frame['snr_index'],
        received_path=str(out.relative_to(r)),received_sha256=sha(out),original_image_path=image['path'],original_image_sha256=image['sha256'],
        original_container_sha256=source['container_sha256'],source_frame_path=str(path.relative_to(r)),source_frame_sha256=h,
        source_trace_sha256=sha(path.with_suffix('.npz')),gate=gate,byte_exact=received==original))
assert len(rows)==300 and sum(v['byte_exact'] for v in rows)==8
assert sum(v['gate']['eligible'] and not v['byte_exact'] for v in rows)==50
exact=[v['case_index'] for v in rows if v['byte_exact']];controls=[exact[0],exact[-1]]
contract=verify();assert contract['passed']==11 and contract['failed']==0
contract.update(helper_sha256=sha(r/'cheng_endpoint_policy.py'),test_sha256=sha(r/'test_cheng_endpoint_policy.py'),new_pure_checks=11,prior_pure_checks=60,total_pure_checks=71)
(run/'stage67_contracts.json').write_text(json.dumps(contract,indent=2),encoding='utf-8')
historical={n:sha(run/n) for n in session['source_receipt_sha256']};historical['stage66_session_audit.json']=sha(run/'stage66_session_audit.json')
historical.update(read('stage66_rate_grid_plan.json')['historical_evidence_sha256'])
plan=dict(created_utc=datetime.now(timezone.utc).isoformat(),stage=67,scope='All 300 frozen single-pass Cheng container receptions on ten development images; explicit erasure policy',
    cases=rows,checkpoint_path=arm['checkpoint_path'],checkpoint_sha256=arm['checkpoint_sha256'],selected_arm_id=arm['arm_id'],
    decoder_threads=4,metric_threads=4,concurrent_children=2,child_timeout_seconds=60,maximum_input_bytes=65536,
    native_indices=[v['case_index'] for v in rows if v['gate']['eligible'] and not v['byte_exact']]+controls,
    positive_control_indices=controls,expected_corrupt_native_cases=50,expected_clean_reference_cases=8,expected_header_erasures=242,
    failure_rule='Keep parser/geometry/native/timeout/invalid-pixel erasures in all 50-frame SNR denominators. No replacement image, quality imputation, or whole-group mean with missing images.',
    infrastructure_rule='Missing validated startup marker or model/asset/setup failure stops the run; never classify it as a channel erasure.',
    summary_rule='Report coverage and erasure outcomes over all 50 frames; decoded-only means explicitly conditional. Full-cohort quality means only if all 50 images exist.',
    receipt_model='Eight byte-identical frames reuse frozen clean references; first/last exact coordinates additionally decoded as positive controls. Fifty corrupt eligible containers receive isolated native decoding.',
    selection='Every eligible corrupted single-pass frame, without quality filtering; two byte-exact positive controls selected in frozen coordinate order.',
    metadata_assumption='Transmitted custom 34-byte CH65 header; original length and checkpoint shared by frozen plan. This is not an identified paper header protocol.',
    metric_lock_sha256=sha(run/'stage47_metrics_lock.json'),contract_sha256=sha(run/'stage67_contracts.json'),historical_evidence_sha256=historical,
    source_sha256={n:sha(r/n) for n in ('cheng_endpoint_policy.py','decode_stage67_received.py','run_stage67_endpoints.py','evaluate_stage67_metrics.py','audit_stage67_endpoints.py','cheng_runtime.py','cheng_stream_container.py','cheng_byte_transport.py')},
    no_training=True,no_new_channel_simulation=True,no_holdout_reselection=True,paper_dataset_identity_established=False,paper_baseline_ready=False,full_paper_reproduction_complete=False)
out=run/'stage67_endpoint_plan.json';assert not out.exists();out.write_text(json.dumps(plan,indent=2),encoding='utf-8')
print(json.dumps(dict(plan_sha256=sha(out),frames=300,native_jobs=len(plan['native_indices']),positive_controls=controls)))
