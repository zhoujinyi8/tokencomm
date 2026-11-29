"""Verify header-only counterfactual inputs and keep all twelve diagnostic outcomes."""
import hashlib,json,math
from pathlib import Path
import numpy as np
from PIL import Image
r=Path(__file__).resolve().parent;run=r/'runs';sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
read=lambda n:json.loads((run/n).read_text(encoding='utf-8'))
plan=read('stage67_metadata_plan.json');result=read('stage67_metadata_probe.json');base=read('stage67_endpoint_plan.json');tp=read('stage66_transport_plan.json')
assert result['all_runs_completed'] and result['plan_sha256']==sha(run/'stage67_metadata_plan.json') and plan['source_sha256']==result['source_sha256']==sha(r/'probe_stage67_metadata.py')
assert plan['base_plan_sha256']==sha(run/'stage67_endpoint_plan.json') and len(plan['cases'])==len(result['cases'])==12
rows=[]
for case,value in zip(plan['cases'],result['cases']):
    raw=base['cases'][case['primary_case_index']];source=next(v for v in tp['streams'] if v['image_index']==case['image_index'])
    clean_path=r/source['container_path'];assert sha(clean_path)==case['original_container_sha256'];clean=clean_path.read_bytes()
    raw_path=r/raw['received_path'];assert sha(raw_path)==case['raw_received_sha256'];received=raw_path.read_bytes();patched=(r/case['received_path']).read_bytes()
    assert patched==clean[:34]+received[34:] and patched[34:]==received[34:] and sha(r/case['received_path'])==case['received_sha256']
    assert case['header_bit_errors']==sum((a^b).bit_count() for a,b in zip(clean[:34],received[:34]))
    assert case['entropy_payload_bit_errors']==sum((a^b).bit_count() for a,b in zip(clean[34:],received[34:]))
    assert value['case_index']==case['case_index'] and value['received_sha256']==case['received_sha256'] and value['plan_sha256']==result['plan_sha256']
    if value['outcome']=='decoded_finite':
        array=run/'stage67_metadata'/f'case{case["case_index"]:02d}.npz';assert sha(array)==value['array_sha256']
        with np.load(array) as a:pixels=a['pixels']
        assert pixels.shape==(1,3,256,256) and np.isfinite(pixels).all() and hashlib.sha256(pixels.astype('<f4',copy=False).tobytes()).hexdigest()==value['pixel_sha256']
        assert sha(r/case['source_image_path'])==case['source_image_sha256']
        with Image.open(r/case['source_image_path']) as source_image:x=np.asarray(source_image.convert('RGB').resize((256,256),Image.Resampling.BILINEAR),dtype=np.float32).transpose(2,0,1)[None]/np.float32(255)
        score=-10*math.log10(float(np.mean(np.square(pixels-x),dtype=np.float64)));assert abs(score-value['psnr_decoded'])<1e-4 and value['model_state_unchanged']
    primary_path=run/'stage67_endpoint_cases'/f'case{case["primary_case_index"]:03d}.json';primary=json.loads(primary_path.read_text(encoding='utf-8'))
    row=dict(case_index=case['case_index'],image_index=case['image_index'],snr_db=case['snr_db'],header_bit_errors=case['header_bit_errors'],entropy_payload_bit_errors=case['entropy_payload_bit_errors'],
        primary_outcome=primary['outcome'],metadata_outcome=value['outcome'],metadata_psnr=value.get('psnr_decoded'),
        header_replacement_changes_bytes=case['header_replacement_changes_bytes'],entropy_payload_unchanged=True)
    if not case['header_replacement_changes_bytes'] and value['outcome']=='decoded_finite' and primary['metrics'] is not None:
        expected=primary.get('pixel_sha256',primary.get('reference_pixel_sha256'));row['unchanged_input_pixel_hash_equal']=value['pixel_sha256']==expected
    rows.append(row)
value=dict(all_checks_passed=True,script_sha256=sha(__file__),plan_sha256=result['plan_sha256'],result_sha256=sha(run/'stage67_metadata_probe.json'),
    cases=12,rows=rows,primary_decoded_frames=sum(v['primary_outcome'] in ('decoded_finite','clean_reference') for v in rows),
    metadata_decoded_frames=sum(v['metadata_outcome']=='decoded_finite' for v in rows),
    all_entropy_payload_bytes_unchanged=True,primary_results_unchanged=True,aggregate_quality_means=None,
    perfect_metadata_airtime_unaccounted=True,exploratory_diagnostic_only=True,paper_baseline_ready=False)
(run/'stage67_metadata_audit.json').write_text(json.dumps(value,indent=2),encoding='utf-8');print(json.dumps(value,indent=2))
