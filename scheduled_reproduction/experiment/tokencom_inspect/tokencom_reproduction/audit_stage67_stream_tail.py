"""Verify preserved entropy prefixes and classify mechanism-only suffix sensitivity."""
import hashlib,json
from pathlib import Path
import numpy as np
from cheng_stream_container import unpack
r=Path(__file__).resolve().parent;run=r/'runs';sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
read=lambda n:json.loads((run/n).read_text(encoding='utf-8'))
plan=read('stage67_tail_plan.json');result=read('stage67_tail_probe.json');base=read('stage67_endpoint_plan.json')
assert result['all_runs_completed'] and result['plan_sha256']==sha(run/'stage67_tail_plan.json') and plan['source_sha256']==result['source_sha256']==sha(r/'probe_stage67_stream_tail.py')
assert len(result['rows'])==6 and plan['base_plan_sha256']==sha(run/'stage67_endpoint_plan.json')
groups={}
for index in plan['indices']:
    case=base['cases'][index];path=r/case['received_path'];assert sha(path)==case['received_sha256'];parsed=unpack(path.read_bytes())
    subset=[v for v in result['rows'] if v['primary_case_index']==index];assert {v['variant'] for v in subset}==set(plan['variants'])
    for row in subset:
        assert row['received_sha256']==case['received_sha256'] and row['checkpoint_sha256']==base['checkpoint_sha256'] and row['original_entropy_prefix_unchanged'] and row['model_state_unchanged']
        suffix={'unaltered':b'','append_zero':bytes(plan['suffix_bytes_per_stream']),'append_55':bytes([0x55])*plan['suffix_bytes_per_stream']}[row['variant']]
        assert row['suffix_bytes_per_stream']==len(suffix)
        for stream in parsed['streams']:assert (stream+suffix)[:len(stream)]==stream
        if row['outcome']=='decoded_finite':
            array=run/'stage67_tail_probe'/f'case{index}_{row["variant"]}.npz';assert sha(array)==row['array_sha256']
            with np.load(array) as a:pixels=a['pixels']
            assert pixels.shape==(1,3,256,256) and np.isfinite(pixels).all() and hashlib.sha256(pixels.astype('<f4',copy=False).tobytes()).hexdigest()==row['pixel_sha256']
    outcomes={v['outcome'] for v in subset};hashes={v.get('pixel_sha256') for v in subset if v['outcome']=='decoded_finite'}
    groups[str(index)]=dict(byte_exact_control=case['byte_exact'],outcomes={v['variant']:v['outcome'] for v in subset},unique_finite_pixel_hashes=len(hashes),
        all_variants_identical=len(outcomes)==1 and outcomes=={'decoded_finite'} and len(hashes)==1,
        suffix_sensitive=len(outcomes)>1 or len(hashes)>1)
    if case['byte_exact']:
        reference=next(v for v in read('stage66_perceptual.json')['cases'] if v['arm_id']==base['selected_arm_id'] and v['image_index']==case['image_index'])
        assert groups[str(index)]['all_variants_identical'] and all(v['pixel_sha256']==reference['decoded_pixel_sha256'] for v in subset)
value=dict(all_checks_passed=True,script_sha256=sha(__file__),plan_sha256=result['plan_sha256'],result_sha256=sha(run/'stage67_tail_probe.json'),
    diagnostic_decodes=6,groups=groups,received_files_unchanged=True,no_quality_means=True,
    interpretation='This post-hoc suffix sensitivity probe motivates checking stream exhaustion/bounds; it is not a repaired receiver, a unique causal attribution, or a performance sample.',paper_baseline_ready=False)
(run/'stage67_tail_audit.json').write_text(json.dumps(value,indent=2),encoding='utf-8');print(json.dumps(value,indent=2))
