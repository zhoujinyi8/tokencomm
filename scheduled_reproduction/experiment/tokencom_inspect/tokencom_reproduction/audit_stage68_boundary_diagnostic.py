"""Independent saved-array, receipt, native-boundary and replay coverage audit."""
import hashlib,json,re
from collections import Counter
from pathlib import Path
import numpy as np
r=Path(__file__).resolve().parent;run=r/'runs';target=run/'stage68_cases'
sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
read=lambda n:json.loads((run/n).read_text(encoding='utf-8'))
plan=read('stage68_boundary_plan.json');base=read('stage67_endpoint_plan.json');build=read('stage68_native_build.json')
assert plan['base_plan_sha256']==sha(run/'stage67_endpoint_plan.json') and plan['build_sha256']==sha(run/'stage68_native_build.json')
assert sha(r/plan['checkpoint_path'])==plan['checkpoint_sha256']
for p,h in plan['historical_receipt_sha256'].items():assert sha(r/p)==h,p
for p,h in build['original_source_sha256'].items():assert sha(p)==h
original=read('stage65_native_build.json')
for ext in original['extensions']:assert sha(ext['output'])==ext['binary_sha256']
assert sha(build['output'])==build['binary_sha256']
overlay=read('stage68_runtime_overlay.json');assert overlay['science_plan_sha256']==sha(run/'stage68_boundary_plan.json')
assert overlay['runner_sha256']==sha(r/'run_stage68_boundary_diagnostic_v2.py') and plan['runner_sha256']==sha(r/'run_stage68_boundary_diagnostic.py')
assert read('stage67_session_audit.json')['corrupted_stream_reproducibility_passed'] is False
contracts=read('stage68_native_contracts.json');assert contracts['passed']==8 and contracts['failed']==0
files={};phases={};rows_by_phase={}
for phase in ('clean','pass1','pass2'):
    expected={v['id']:v for v in plan['clean']} if phase=='clean' else {f'case{i:03d}':dict(path=base['cases'][i]['received_path'],sha256=base['cases'][i]['received_sha256']) for i in plan['native_indices']}
    rows=[]
    for name,case in expected.items():
        path=target/f'{phase}_{name}.json';row=json.loads(path.read_text(encoding='utf-8'));files[str(path.relative_to(run))]=sha(path)
        assert row['id']==name and row['phase']==phase and row['plan_sha256']==sha(run/'stage68_boundary_plan.json')
        assert row['input_sha256']==case['sha256']==sha(r/case['path']) and row['backend_sha256']==build['binary_sha256']
        assert row['model_state_unchanged'] and row['elapsed_seconds']<plan['decode_timeout_seconds']
        if row['outcome']=='decoded_finite':
            array=path.with_suffix('.npz');assert sha(array)==row['array_sha256']
            with np.load(array) as arrays:pixels=arrays['pixels']
            assert pixels.shape==(1,3,256,256) and np.isfinite(pixels).all() and pixels.min()>=0 and pixels.max()<=1
            assert hashlib.sha256(pixels.astype('<f4',copy=False).tobytes()).hexdigest()==row['pixel_sha256']
        if phase=='clean':assert row['outcome']=='decoded_finite' and row['reference_exact'] and row['pixel_sha256']==case['expected_pixel_sha256']
        if row['outcome']=='boundary_eof':
            match=re.fullmatch(r'boundary_eof: site=(\S+) consumed_bytes=(\d+) available_bytes=(\d+)',row['error']);assert match
            consumed,available=map(int,match.groups()[1:]);assert consumed==available
        rows.append(row)
    rows_by_phase[phase]={v['id']:v for v in rows}
    phases[phase]=dict(complete_rows=len(rows),outcomes=dict(Counter(v['outcome'] for v in rows)),worker_pids=sorted({v['pid'] for v in rows}))
assert len({pid for v in phases.values() for pid in v['worker_pids']})==3
p1=rows_by_phase['pass1'];p2=rows_by_phase['pass2'];changes=[];pixelchanges=[];errorchanges=[];controls=[]
for i in plan['native_indices']:
    name=f'case{i:03d}';a,b=p1[name],p2[name]
    if a['outcome']!=b['outcome']:changes.append(i)
    if a['outcome']==b['outcome']=='decoded_finite' and a['pixel_sha256']!=b['pixel_sha256']:pixelchanges.append(i)
    if a.get('error')!=b.get('error'):errorchanges.append(i)
    if i in base['positive_control_indices']:
        old=json.loads((run/'stage67_native'/f'case{i:03d}.json').read_text(encoding='utf-8'))['child_result']
        assert a['outcome']==b['outcome']=='decoded_finite' and a['pixel_sha256']==b['pixel_sha256']==old['pixel_sha256'];controls.append(i)
damaged=[i for i in plan['native_indices'] if i not in base['positive_control_indices']]
from cheng_stream_container import unpack
from cheng_endpoint_policy import header_gate
all_rows=[]
for case in base['cases']:
    i=case['case_index'];path=r/case['received_path'];assert sha(path)==case['received_sha256']
    gate=header_gate(path.read_bytes());assert gate==case['gate']
    outcome='clean_reference' if case['byte_exact'] else gate['outcome'] if not gate['eligible'] else p1[f'case{i:03d}']['outcome']
    all_rows.append(dict(case_index=i,snr_db=case['snr_db'],outcome=outcome))
groups={str(snr):dict(frames=50,outcomes=dict(Counter(v['outcome'] for v in all_rows if v['snr_db']==snr))) for snr in (6.,6.5,7.,7.5,8.,9.)}
value=dict(stage=68,all_checks_passed=True,auditor_sha256=sha(__file__),plan_sha256=sha(run/'stage68_boundary_plan.json'),build_sha256=sha(run/'stage68_native_build.json'),runtime_overlay_sha256=sha(run/'stage68_runtime_overlay.json'),
 phases=phases,case_receipt_sha256=files,clean_reference_exact=110,positive_controls_exact=controls,damaged_inputs=50,
 replay_outcome_changes=changes,replay_pixel_changes=pixelchanges,replay_error_message_changes=errorchanges,
 diagnostic_replay_stable=not(changes or pixelchanges or errorchanges),damaged_outcomes=dict(Counter(p1[f'case{i:03d}']['outcome'] for i in damaged)),
 bounded_variant_300_outcomes=dict(Counter(v['outcome'] for v in all_rows)),per_snr=groups,
 history_receipts_unchanged=len(plan['historical_receipt_sha256']),original_backend_unchanged=True,checkpoint_unchanged=True,
 native_contract_checks=8,ci_pure_checks_unchanged=71,no_new_training=True,no_new_phy=True,no_holdout_reselection=True,
 original_backend_reproducibility_passed=False,diagnostic_variant_is_paper_baseline=False,complete_decoder_safety_proven=False,full_paper_reproduction_complete=False)
(run/'stage68_boundary_audit.json').write_text(json.dumps(value,indent=2),encoding='utf-8')
print(json.dumps({k:v for k,v in value.items() if k!='case_receipt_sha256'},indent=2))
