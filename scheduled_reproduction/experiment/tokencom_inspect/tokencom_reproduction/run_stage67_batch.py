"""Bounded initialized worker, restart after native failure; frozen model checked after every case."""
import argparse,hashlib,json,os,subprocess,time,uuid
from pathlib import Path
p=argparse.ArgumentParser();p.add_argument('--child-indices');p.add_argument('--token');p.add_argument('--replay',action='store_true');p.add_argument('--max-minutes',type=float,default=20);args=p.parse_args()
r=Path(__file__).resolve().parent;run=r/'runs';sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
read=lambda n:json.loads((run/n).read_text(encoding='utf-8'));plan=read('stage67_endpoint_plan.json');overlay=read('stage67_batch_overlay.json')
assert overlay['worker_sha256']==sha(__file__) and overlay['base_plan_sha256']==sha(run/'stage67_endpoint_plan.json')
for n,h in plan['source_sha256'].items():assert sha(r/n)==h
target=run/('stage67_batch_replay' if args.replay else 'stage67_native');target.mkdir(exist_ok=True)
if args.child_indices is not None:
    import ctypes
    if os.name=='nt':ctypes.windll.kernel32.SetErrorMode(0x0001|0x0002)
    import torch,numpy as np
    from PIL import Image
    from cheng_runtime import activate
    from cheng_stream_container import unpack
    from cheng_endpoint_policy import header_gate
    activate();torch.set_num_threads(1)
    from compressai.zoo.image import model_architectures
    checkpoint=r/plan['checkpoint_path'];assert sha(checkpoint)==plan['checkpoint_sha256']
    state=torch.load(checkpoint,map_location='cpu',weights_only=True)['state_dict'];model=model_architectures['cheng2020-anchor'].from_state_dict(state).eval();model.update(force=True)
    assert set(model.state_dict())==set(state) and all(torch.equal(v,state[k]) for k,v in model.state_dict().items())
    common=dict(plan_sha256=sha(run/'stage67_endpoint_plan.json'),runtime_overlay_sha256=sha(run/'stage67_batch_overlay.json'),child_sha256=sha(__file__),
        checkpoint_sha256=plan['checkpoint_sha256'],worker_pid=os.getpid(),token=args.token,setup_state_tensors_equal=True)
    (target/(args.token+'.worker_ready.json')).write_text(json.dumps(common,indent=2),encoding='utf-8')
    for index in map(int,args.child_indices.split(',')):
        assert index in plan['native_indices'];case=plan['cases'][index];prefix=target/f'case{index:03d}'
        path=r/case['received_path'];assert sha(path)==case['received_sha256'] and header_gate(path.read_bytes())['eligible'];parsed=unpack(path.read_bytes())
        identity=dict(common,case_index=index,received_sha256=case['received_sha256'])
        prefix.with_suffix('.ready.json').write_text(json.dumps(identity,indent=2),encoding='utf-8');started=time.monotonic()
        torch.set_num_threads(plan['decoder_threads'])
        try:
            with torch.inference_mode():pixels=model.decompress([[s] for s in parsed['streams']],parsed['shape'])['x_hat'].cpu().numpy()
        except Exception as exc:value=dict(identity,outcome='erasure_native',error_type=type(exc).__name__,error=str(exc)[:300])
        else:
            if not (pixels.shape==(1,3,256,256) and pixels.dtype==np.float32 and np.isfinite(pixels).all() and pixels.min()>=0 and pixels.max()<=1):value=dict(identity,outcome='erasure_invalid_pixels')
            else:
                image=r/case['original_image_path'];assert sha(image)==case['original_image_sha256']
                with Image.open(image) as source:original=np.asarray(source.convert('RGB').resize((256,256),Image.Resampling.BILINEAR),dtype=np.float32).transpose(2,0,1)[None]/np.float32(255)
                import math
                mse=float(np.mean(np.square(pixels-original),dtype=np.float64));assert math.isfinite(mse) and mse>0
                array=prefix.with_suffix('.npz');np.savez_compressed(array,pixels=pixels)
                value=dict(identity,outcome='decoded_finite',pixel_sha256=hashlib.sha256(pixels.astype('<f4',copy=False).tobytes()).hexdigest(),array_sha256=sha(array),psnr_decoded=-10*math.log10(mse),encoder_called=False)
        assert all(torch.equal(v,state[k]) for k,v in model.state_dict().items())
        value['model_state_unchanged']=True;child_path=prefix.with_suffix('.child.json');child_path.write_text(json.dumps(value,indent=2),encoding='utf-8')
        row=dict(case_index=index,plan_sha256=common['plan_sha256'],received_sha256=case['received_sha256'],runtime_overlay_sha256=common['runtime_overlay_sha256'],
            outcome=value['outcome'],ready_sha256=sha(prefix.with_suffix('.ready.json')),child_result_sha256=sha(child_path),child_result=value,
            child_sha256=sha(__file__),elapsed_seconds=time.monotonic()-started,exit_code=0,timed_out=False,metrics=None)
        tmp=prefix.with_suffix('.tmp.json');tmp.write_text(json.dumps(row,indent=2),encoding='utf-8');os.replace(tmp,prefix.with_suffix('.json'))
        print(f'Batch received case={index} outcome={row["outcome"]}',flush=True)
else:
    assert 0<args.max_minutes<=25;deadline=time.monotonic()+args.max_minutes*60;python=r.parents[1]/'cheng_env/Scripts/python.exe'
    pending=[i for i in plan['native_indices'] if not (target/f'case{i:03d}.json').exists()]
    while pending and time.monotonic()<deadline:
        token=uuid.uuid4().hex;started=time.monotonic();current=None;current_started=None
        stdout=open(target/(token+'.stdout.log'),'wb');stderr=open(target/(token+'.stderr.log'),'wb')
        command=[str(python),str(Path(__file__).resolve()),'--child-indices',','.join(map(str,pending)),'--token',token]+(['--replay'] if args.replay else [])
        child=subprocess.Popen(command,cwd=r,stdout=stdout,stderr=stderr,creationflags=subprocess.CREATE_NO_WINDOW if os.name=='nt' else 0)
        phase='setup';timed_out=False
        while child.poll() is None:
            available=[i for i in pending if not (target/f'case{i:03d}.json').exists()]
            if not available:break
            index=available[0];ready=target/f'case{index:03d}.ready.json'
            if ready.exists():
                try:marker=json.loads(ready.read_text(encoding='utf-8'))
                except (ValueError,OSError):marker={}
                if marker.get('token')==token and current!=index:current=index;current_started=time.monotonic();phase='decode'
            limit=current_started+plan['child_timeout_seconds'] if current_started is not None else started+overlay['setup_timeout_seconds']
            if time.monotonic()>=min(limit,deadline):timed_out=True;break
            try:child.wait(timeout=.25)
            except subprocess.TimeoutExpired:pass
        if child.poll() is None:
            if not [i for i in pending if not (target/f'case{i:03d}.json').exists()]:child.wait(timeout=10)
            else:
                if os.name=='nt':subprocess.run(['taskkill','/PID',str(child.pid),'/T','/F'],stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL,check=False)
                else:child.kill()
                child.wait(timeout=10)
        stdout.close();stderr.close()
        remaining=[i for i in pending if not (target/f'case{i:03d}.json').exists()]
        event=dict(token=token,exit_code=child.returncode,phase=phase,timed_out=timed_out,remaining_indices=remaining,current_case=current)
        (target/(token+'.worker_event.json')).write_text(json.dumps(event,indent=2),encoding='utf-8')
        if remaining:
            if current is None:raise RuntimeError('Batch model setup failed; not classified as a channel erasure')
            if current==remaining[0]:
                prefix=target/f'case{current:03d}';outcome='erasure_timeout' if timed_out else 'erasure_native'
                row=dict(case_index=current,plan_sha256=sha(run/'stage67_endpoint_plan.json'),received_sha256=plan['cases'][current]['received_sha256'],
                    runtime_overlay_sha256=sha(run/'stage67_batch_overlay.json'),child_sha256=sha(__file__),ready_sha256=sha(prefix.with_suffix('.ready.json')),
                    outcome=outcome,exit_code=child.returncode,timed_out=timed_out,metrics=None)
                prefix.with_suffix('.json').write_text(json.dumps(row,indent=2),encoding='utf-8')
        pending=[i for i in plan['native_indices'] if not (target/f'case{i:03d}.json').exists()]
    files={f'case{i:03d}.json':sha(target/f'case{i:03d}.json') for i in plan['native_indices'] if (target/f'case{i:03d}.json').exists()}
    value=dict(plan_sha256=sha(run/'stage67_endpoint_plan.json'),worker_sha256=sha(__file__),runtime_overlay_sha256=sha(run/'stage67_batch_overlay.json'),
        completed_native_jobs=len(files),expected_native_jobs=len(plan['native_indices']),complete=len(files)==len(plan['native_indices']),case_sha256=files,remaining_indices=pending,no_training=True,no_new_phy=True)
    (run/('stage67_batch_replay_progress.json' if args.replay else 'stage67_native_progress.json')).write_text(json.dumps(value,indent=2),encoding='utf-8');print(json.dumps({k:v for k,v in value.items() if k!='case_sha256'}))
