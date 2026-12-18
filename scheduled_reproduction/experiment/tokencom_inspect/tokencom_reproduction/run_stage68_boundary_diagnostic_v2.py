"""Frozen clean compatibility then two independent bounded-decoder diagnostic passes."""
import argparse,hashlib,json,os,subprocess,time,sys
from pathlib import Path
from datetime import datetime,timezone
r=Path(__file__).resolve().parent;run=r/'runs';target=run/'stage68_cases';target.mkdir(exist_ok=True)
sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
read=lambda n:json.loads((run/n).read_text(encoding='utf-8'))
write=lambda p,v:Path(p).write_text(json.dumps(v,indent=2),encoding='utf-8')
p=argparse.ArgumentParser();p.add_argument('--prepare',action='store_true');p.add_argument('--child',choices=['clean','pass1','pass2']);p.add_argument('--phase',choices=['clean','pass1','pass2']);a=p.parse_args()
planpath=run/'stage68_boundary_plan.json'
base=read('stage67_endpoint_plan.json');build=read('stage68_native_build.json')
if a.prepare:
    clean=[]
    for index in range(100):
        prefix=run/'stage66_holdout_cases'/f'image{index:03d}';v=json.loads(prefix.with_suffix('.json').read_text(encoding='utf-8'))
        clean.append(dict(id=f'holdout{index:03d}',path=str(prefix.with_suffix('.ch65').relative_to(r)),sha256=v['container_sha256'],expected_pixel_sha256=v['decoded_pixels_sha256']))
    for v in read('stage66_transport_plan.json')['streams']:
        ref=next(row for row in read('stage66_perceptual.json')['cases'] if row['arm_id']=='lambda_00015' and row['image_index']==v['image_index'])
        clean.append(dict(id=f"development{v['image_index']:02d}",path=v['container_path'],sha256=v['container_sha256'],expected_pixel_sha256=ref['decoded_pixel_sha256']))
    assert len(clean)==110
    files={str(p.relative_to(r)):sha(p) for p in run.glob('stage6[567]_*.json')}
    # Immutable source references include the original native receipt and all earlier scientific receipts.
    plan=dict(stage=68,created_utc=datetime.now(timezone.utc).isoformat(),scope='Diagnostic backend variant, no paper quality claim',
        runner_sha256=sha(__file__),builder_sha256=sha(r/'build_stage68_bounded_backend.py'),build_sha256=sha(run/'stage68_native_build.json'),
        base_plan_sha256=sha(run/'stage67_endpoint_plan.json'),checkpoint_path=base['checkpoint_path'],checkpoint_sha256=base['checkpoint_sha256'],
        clean=clean,native_indices=base['native_indices'],decoder_threads=4,setup_threads=1,setup_timeout_seconds=300,decode_timeout_seconds=60,
        clean_acceptance='All 110 decoded pixel hashes must equal the original clean codec references before corrupted-input phases are allowed.',
        damaged_acceptance='Both passes must complete all 52 inputs; report every status/error/pixel hash without discarding failures. Stable diagnostics do not repair original backend or prove corrupted output correctness.',
        historical_receipt_sha256=files,no_training=True,no_new_phy=True,no_holdout_selection=True,original_reproducibility_gate_remains_failed=True,paper_baseline_ready=False)
    for row in clean:assert sha(r/row['path'])==row['sha256']
    assert not planpath.exists();write(planpath,plan);print('Frozen clean cases',len(clean),'damaged/control inputs',len(base['native_indices']))
    sys.exit()
plan=read(planpath.name);assert plan['runner_sha256']==sha(r/'run_stage68_boundary_diagnostic.py') and read('stage68_runtime_overlay.json')['runner_sha256']==sha(__file__) and plan['build_sha256']==sha(run/'stage68_native_build.json') and plan['base_plan_sha256']==sha(run/'stage67_endpoint_plan.json')
phase=a.child or a.phase;assert phase
if phase!='clean':
    cleanrows=[json.loads((target/f"clean_{v['id']}.json").read_text(encoding='utf-8')) for v in plan['clean']]
    assert all(v['outcome']=='decoded_finite' and v['reference_exact'] for v in cleanrows)
if a.child:
    import ctypes
    if os.name=='nt':ctypes.windll.kernel32.SetErrorMode(0x0001|0x0002)
    from cheng_runtime import activate
    _,source,compressai=activate()
    # Activate alternate module before importing model and entropy classes.
    import importlib.util
    output=Path(build['output']);assert sha(output)==build['binary_sha256']
    spec=importlib.util.spec_from_file_location('ans_bound68',output);bounded=importlib.util.module_from_spec(spec);spec.loader.exec_module(bounded)
    sys.modules['compressai.ans']=bounded;compressai.ans=bounded
    import torch,numpy as np
    torch.set_num_threads(plan['setup_threads'])
    from compressai.zoo.image import model_architectures
    import compressai.models.google as google
    google.RansDecoder=bounded.RansDecoder
    google.BufferedRansEncoder=bounded.BufferedRansEncoder
    assert google.RansDecoder is bounded.RansDecoder
    from cheng_stream_container import unpack
    state=torch.load(r/plan['checkpoint_path'],map_location='cpu',weights_only=True)['state_dict']
    assert sha(r/plan['checkpoint_path'])==plan['checkpoint_sha256']
    model=model_architectures['cheng2020-anchor'].from_state_dict(state).eval();model.update(force=True)
    assert all(torch.equal(v,state[k]) for k,v in model.state_dict().items())
    assert isinstance(model.entropy_bottleneck.entropy_coder._decoder,bounded.RansDecoder)
    write(target/f'{phase}_worker_ready.json',dict(pid=os.getpid(),phase=phase,backend_sha256=build['binary_sha256'],plan_sha256=sha(planpath)))
    cases=plan['clean'] if phase=='clean' else [dict(id=f'case{i:03d}',path=base['cases'][i]['received_path'],sha256=base['cases'][i]['received_sha256'],case_index=i) for i in plan['native_indices']]
    for case in cases:
        prefix=target/f"{phase}_{case['id']}";path=r/case['path'];assert sha(path)==case['sha256'];parsed=unpack(path.read_bytes())
        identity=dict(id=case['id'],phase=phase,case_index=case.get('case_index'),plan_sha256=sha(planpath),input_sha256=case['sha256'],backend_sha256=build['binary_sha256'],pid=os.getpid())
        write(prefix.with_suffix('.ready.json'),identity);started=time.monotonic();torch.set_num_threads(plan['decoder_threads'])
        try:
            with torch.inference_mode():pixels=model.decompress([[s] for s in parsed['streams']],parsed['shape'])['x_hat'].cpu().numpy()
        except RuntimeError as exc:
            reason=str(exc)
            outcome='boundary_eof' if reason.startswith('boundary_eof:') else 'boundary_format' if reason.startswith('boundary_format:') else 'boundary_bypass_width' if reason.startswith('boundary_bypass_width:') else 'native_exception'
            row=dict(identity,outcome=outcome,error=reason)
        else:
            valid=pixels.shape==(1,3,256,256) and np.isfinite(pixels).all() and pixels.min()>=0 and pixels.max()<=1
            row=dict(identity,outcome='decoded_finite' if valid else 'invalid_pixels')
            if valid:
                pixelsha=hashlib.sha256(pixels.astype('<f4',copy=False).tobytes()).hexdigest();np.savez_compressed(prefix.with_suffix('.npz'),pixels=pixels)
                row.update(pixel_sha256=pixelsha,array_sha256=sha(prefix.with_suffix('.npz')))
                if phase=='clean':row['reference_exact']=pixelsha==case['expected_pixel_sha256']
        assert all(torch.equal(v,state[k]) for k,v in model.state_dict().items())
        row.update(model_state_unchanged=True,elapsed_seconds=time.monotonic()-started)
        write(prefix.with_suffix('.json'),row);print(phase,case['id'],row['outcome'],row.get('reference_exact',''),flush=True)
        if phase=='clean' and not row.get('reference_exact'):raise RuntimeError('Clean compatibility failed; diagnostic suspended')
else:
    ready=target/f'{phase}_worker_ready.json';assert not ready.exists(),'Phase already started; preserve evidence instead of overwriting'
    with open(target/f'{phase}.stdout.log','wb') as out,open(target/f'{phase}.stderr.log','wb') as err:
        child=subprocess.Popen([str(r.parents[1]/'cheng_env/Scripts/python.exe'),str(Path(__file__).resolve()),'--child',phase],cwd=r,stdout=out,stderr=err,creationflags=subprocess.CREATE_NO_WINDOW if os.name=='nt' else 0)
        start=time.monotonic();current=None;case_start=None
        while child.poll() is None:
            markers=[v for v in target.glob(f'{phase}_*.ready.json') if not v.with_name(v.name.replace('.ready.json','.json')).exists() and 'worker' not in v.name]
            if markers:
                mark=max(markers,key=lambda v:v.stat().st_mtime)
                if mark!=current:current=mark;case_start=time.monotonic()
            limit=(case_start+plan['decode_timeout_seconds']) if case_start else (start+plan['setup_timeout_seconds'])
            if time.monotonic()>limit:
                subprocess.run(['taskkill','/PID',str(child.pid),'/T','/F'],check=True,stdout=subprocess.DEVNULL);child.wait(timeout=10)
                raise RuntimeError('Diagnostic infrastructure/decode timeout retained; no scientific success claim')
            try:child.wait(timeout=.5)
            except subprocess.TimeoutExpired:pass
        assert child.returncode==0,f'Worker failed: {phase}; see preserved stderr'
    rows=[json.loads(v.read_text(encoding='utf-8')) for v in sorted(target.glob(f'{phase}_*.json')) if not v.name.endswith('.ready.json')]
    from collections import Counter
    result=dict(phase=phase,plan_sha256=sha(planpath),complete=len(rows)==(110 if phase=='clean' else 52),rows=len(rows),outcomes=dict(Counter(v['outcome'] for v in rows)),worker_exit_code=child.returncode,
        all_model_states_unchanged=all(v['model_state_unchanged'] for v in rows),clean_pixel_hashes_exact=all(v.get('reference_exact',True) for v in rows))
    assert result['complete'];write(run/f'stage68_{phase}_progress.json',result);print(json.dumps(result,indent=2))
