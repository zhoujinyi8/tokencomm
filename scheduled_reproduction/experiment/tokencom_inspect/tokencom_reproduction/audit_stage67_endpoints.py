"""Reconstruct all 300 received streams, check saved native pixels and recompute coverage gates."""
import hashlib,json,math
from pathlib import Path
import numpy as np
from PIL import Image
from cheng_byte_transport import packet_bytes
from cheng_endpoint_policy import header_gate,summarize_group
r=Path(__file__).resolve().parent;run=r/'runs';sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
read=lambda n:json.loads((run/n).read_text(encoding='utf-8'))
plan=read('stage67_endpoint_plan.json');progress=read('stage67_native_progress.json');metrics=read('stage67_endpoint_metrics.json')
assert progress['complete'] and progress['plan_sha256']==metrics['plan_sha256']==sha(run/'stage67_endpoint_plan.json')
assert metrics['native_progress_sha256']==sha(run/'stage67_native_progress.json') and metrics['script_sha256']==sha(r/'evaluate_stage67_metrics.py')
for n,h in plan['source_sha256'].items():assert sha(r/n)==h
for n,h in plan['historical_evidence_sha256'].items():assert sha(run/n)==h
assert sha(r/plan['checkpoint_path'])==plan['checkpoint_sha256'] and sha(run/'stage47_metrics_lock.json')==plan['metric_lock_sha256']
references={v['image_index']:v for v in read('stage66_perceptual.json')['cases'] if v['arm_id']==plan['selected_arm_id']}
tp=read('stage66_transport_plan.json');rows=[];controls=[];native_outcomes={}
for case in plan['cases']:
    i=case['case_index'];source=r/case['source_frame_path'];assert sha(source)==case['source_frame_sha256'] and sha(source.with_suffix('.npz'))==case['source_trace_sha256']
    original_source=next(v for v in tp['streams'] if v['image_index']==case['image_index']);original=(r/original_source['container_path']).read_bytes()
    with np.load(source.with_suffix('.npz')) as a:received=packet_bytes(a['final_single_pass_padded'],len(original))
    assert (r/case['received_path']).read_bytes()==received and sha(r/case['received_path'])==case['received_sha256']
    assert header_gate(received)==case['gate'] and case['byte_exact']==(received==original)
    path=run/'stage67_endpoint_cases'/f'case{i:03d}.json';assert sha(path)==metrics['case_sha256'][path.name];row=json.loads(path.read_text(encoding='utf-8'))
    assert row['case_index']==i and all(row[k]==case[k] for k in ('image_index','trial','snr_db','received_sha256'))
    if i in plan['native_indices']:
        native_path=run/'stage67_native'/f'case{i:03d}.json';assert sha(native_path)==progress['case_sha256'][native_path.name]
        native=json.loads(native_path.read_text(encoding='utf-8'));native_outcomes[native['outcome']]=native_outcomes.get(native['outcome'],0)+1
        assert native['plan_sha256']==metrics['plan_sha256'] and native['received_sha256']==case['received_sha256']
        assert sha(native_path.with_suffix('.ready.json'))==native['ready_sha256']
        if native['outcome']=='decoded_finite':
            result=native['child_result'];assert sha(native_path.with_suffix('.child.json'))==native['child_result_sha256']
            assert sha(native_path.with_suffix('.npz'))==result['array_sha256']
            with np.load(native_path.with_suffix('.npz')) as saved:pixels=saved['pixels']
            assert pixels.shape==(1,3,256,256) and pixels.dtype==np.float32 and np.isfinite(pixels).all() and pixels.min()>=0 and pixels.max()<=1
            assert hashlib.sha256(pixels.astype('<f4',copy=False).tobytes()).hexdigest()==result['pixel_sha256']
            with Image.open(r/case['original_image_path']) as source_image:x=np.asarray(source_image.convert('RGB').resize((256,256),Image.Resampling.BILINEAR),dtype=np.float32).transpose(2,0,1)[None]/np.float32(255)
            score=-10*math.log10(float(np.mean(np.square(pixels-x),dtype=np.float64)));assert abs(score-result['psnr_decoded'])<1e-4
            if case['byte_exact']:
                assert result['pixel_sha256']==references[case['image_index']]['decoded_pixel_sha256'];controls.append(dict(case_index=i,pixel_hash_equal=True))
            else:assert row['outcome']=='decoded_finite' and row['pixel_sha256']==result['pixel_sha256'] and abs(row['metrics']['psnr_decoded']-score)<1e-4
        elif not case['byte_exact']:assert row['outcome']==native['outcome'] and row['metrics'] is None
    if case['byte_exact']:assert row['outcome']=='clean_reference' and row['metrics']=={k:references[case['image_index']][k] for k in ('psnr_decoded','lpips_normalized','clip_clipped')}
    elif not case['gate']['eligible']:assert row['outcome']==case['gate']['outcome'] and row['metrics'] is None
    rows.append(row)
assert len(rows)==300 and len(controls)==2
groups={str(snr):summarize_group([v for v in rows if v['snr_db']==snr]) for snr in (6.,6.5,7.,7.5,8.,9.)};assert groups==metrics['per_snr']
value=dict(all_checks_passed=True,complete=True,script_sha256=sha(__file__),plan_sha256=metrics['plan_sha256'],metrics_sha256=sha(run/'stage67_endpoint_metrics.json'),
    outcome_rows=300,native_jobs=len(plan['native_indices']),native_outcomes=native_outcomes,positive_controls=controls,per_snr=groups,
    decoded_outcomes=sum(v['metrics'] is not None for v in rows),erasure_outcomes=sum(v['metrics'] is None for v in rows),
    historical_artifacts_unchanged=len(plan['historical_evidence_sha256']),checkpoint_unchanged=True,no_training=True,no_new_phy=True,
    no_failure_imputation=True,paper_dataset_identity_established=False,paper_baseline_ready=False,full_paper_reproduction_complete=False,
    case_sha256=metrics['case_sha256'],per_frame_outcomes=rows)
(run/'stage67_endpoint_audit.json').write_text(json.dumps(value,indent=2),encoding='utf-8');print(json.dumps({k:v for k,v in value.items() if k not in ('case_sha256','per_frame_outcomes')},indent=2))
