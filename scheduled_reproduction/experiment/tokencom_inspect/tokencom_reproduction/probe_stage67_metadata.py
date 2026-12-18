"""Separate perfect-source-metadata sensitivity probe; never modifies the primary received streams."""
import argparse,hashlib,json,math,os,subprocess,time,uuid
from pathlib import Path
p=argparse.ArgumentParser();p.add_argument('--prepare',action='store_true');p.add_argument('--child',action='store_true');p.add_argument('--token');p.add_argument('--indices');args=p.parse_args()
r=Path(__file__).resolve().parent;run=r/'runs';sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
read=lambda n:json.loads((run/n).read_text(encoding='utf-8'));base=read('stage67_endpoint_plan.json');plan_path=run/'stage67_metadata_plan.json';target=run/'stage67_metadata';target.mkdir(exist_ok=True)
if args.prepare:
    from datetime import datetime,timezone
    transport=read('stage66_transport_plan.json');cases=[]
    for original in base['cases']:
        if original['image_index'] not in (0,9) or original['trial']!=0:continue
        source=next(v for v in transport['streams'] if v['image_index']==original['image_index']);clean=(r/source['container_path']).read_bytes();received=(r/original['received_path']).read_bytes()
        patched=clean[:34]+received[34:];assert len(patched)==len(received) and patched[34:]==received[34:]
        path=target/f'input{len(cases):02d}.ch65';assert not path.exists();path.write_bytes(patched)
        cases.append(dict(case_index=len(cases),primary_case_index=original['case_index'],image_index=original['image_index'],trial=0,snr_db=original['snr_db'],
            received_path=str(path.relative_to(r)),received_sha256=sha(path),raw_received_sha256=original['received_sha256'],
            original_container_sha256=source['container_sha256'],source_image_path=original['original_image_path'],source_image_sha256=original['original_image_sha256'],
            header_bit_errors=sum((a^b).bit_count() for a,b in zip(clean[:34],received[:34])),entropy_payload_bit_errors=sum((a^b).bit_count() for a,b in zip(clean[34:],received[34:])),
            raw_primary_gate=original['gate'],header_replacement_changes_bytes=patched!=received))
    assert len(cases)==12 and {(v['image_index'],v['snr_db']) for v in cases}=={(i,s) for i in (0,9) for s in (6.,6.5,7.,7.5,8.,9.)}
    plan=dict(created_utc=datetime.now(timezone.utc).isoformat(),source_sha256=sha(__file__),base_plan_sha256=sha(run/'stage67_endpoint_plan.json'),cases=cases,
        checkpoint_path=base['checkpoint_path'],checkpoint_sha256=base['checkpoint_sha256'],decoder_threads=4,setup_timeout_seconds=300,decode_timeout_seconds=60,
        scope='Exploratory 12-coordinate perfect metadata sensitivity. First/last development image, trial0, every SNR. No quality-based selection.',
        receiver_assumption='Replace ONLY the custom 34-byte header with exact sender metadata; received entropy-body bytes and prior channel traces are unchanged. Perfect metadata delivery cost is not established.',
        no_primary_result_changes=True,no_error_correction_of_entropy_payload=True,no_failure_imputation=True,paper_baseline_ready=False)
    assert not plan_path.exists();plan_path.write_text(json.dumps(plan,indent=2),encoding='utf-8');print(json.dumps(dict(cases=12,plan_sha256=sha(plan_path))))
else:
    plan=read(plan_path.name);assert plan['source_sha256']==sha(__file__) and plan['base_plan_sha256']==sha(run/'stage67_endpoint_plan.json')
    if args.child:
        import ctypes
        if os.name=='nt':ctypes.windll.kernel32.SetErrorMode(0x0001|0x0002)
        import torch,numpy as np
        from PIL import Image
        from cheng_runtime import activate
        from cheng_stream_container import unpack
        from cheng_endpoint_policy import header_gate
        activate();torch.set_num_threads(1)
        from compressai.zoo.image import model_architectures
        assert sha(r/plan['checkpoint_path'])==plan['checkpoint_sha256']
        state=torch.load(r/plan['checkpoint_path'],map_location='cpu',weights_only=True)['state_dict'];model=model_architectures['cheng2020-anchor'].from_state_dict(state).eval();model.update(force=True)
        assert all(torch.equal(v,state[k]) for k,v in model.state_dict().items())
        (target/(args.token+'.ready.json')).write_text(json.dumps(dict(token=args.token,model_state_equal=True)),encoding='utf-8')
        for index in map(int,args.indices.split(',')):
            case=plan['cases'][index];path=r/case['received_path'];assert sha(path)==case['received_sha256'] and header_gate(path.read_bytes())['eligible'];parsed=unpack(path.read_bytes())
            prefix=target/f'case{index:02d}';prefix.with_suffix('.ready.json').write_text(json.dumps(dict(token=args.token,case_index=index)),encoding='utf-8')
            identity=dict(case_index=index,plan_sha256=sha(plan_path),received_sha256=case['received_sha256'],checkpoint_sha256=plan['checkpoint_sha256'],worker_pid=os.getpid())
            torch.set_num_threads(plan['decoder_threads'])
            try:
                with torch.inference_mode():pixels=model.decompress([[s] for s in parsed['streams']],parsed['shape'])['x_hat'].cpu().numpy()
            except Exception as exc:value=dict(identity,outcome='erasure_native',error_type=type(exc).__name__)
            else:
                if not (pixels.shape==(1,3,256,256) and np.isfinite(pixels).all() and pixels.min()>=0 and pixels.max()<=1):value=dict(identity,outcome='erasure_invalid_pixels')
                else:
                    with Image.open(r/case['source_image_path']) as source:x=np.asarray(source.convert('RGB').resize((256,256),Image.Resampling.BILINEAR),dtype=np.float32).transpose(2,0,1)[None]/np.float32(255)
                    array=prefix.with_suffix('.npz');np.savez_compressed(array,pixels=pixels);mse=float(np.mean(np.square(pixels-x),dtype=np.float64));assert mse>0 and math.isfinite(mse)
                    value=dict(identity,outcome='decoded_finite',pixel_sha256=hashlib.sha256(pixels.astype('<f4',copy=False).tobytes()).hexdigest(),array_sha256=sha(array),psnr_decoded=-10*math.log10(mse))
            assert all(torch.equal(v,state[k]) for k,v in model.state_dict().items());value['model_state_unchanged']=True
            prefix.with_suffix('.json').write_text(json.dumps(value,indent=2),encoding='utf-8');print(f'Metadata sensitivity case={index} outcome={value["outcome"]}',flush=True)
    else:
        python=r.parents[1]/'cheng_env/Scripts/python.exe';pending=[i for i in range(12) if not (target/f'case{i:02d}.json').exists()]
        while pending:
            token=uuid.uuid4().hex;current=None;started=time.monotonic();case_started=None;timed=False
            with open(target/(token+'.stdout.log'),'wb') as stdout,open(target/(token+'.stderr.log'),'wb') as stderr:
                child=subprocess.Popen([str(python),str(Path(__file__).resolve()),'--child','--token',token,'--indices',','.join(map(str,pending))],cwd=r,stdout=stdout,stderr=stderr,creationflags=subprocess.CREATE_NO_WINDOW if os.name=='nt' else 0)
                while child.poll() is None:
                    missing=[i for i in pending if not (target/f'case{i:02d}.json').exists()]
                    if not missing:break
                    i=missing[0];ready=target/f'case{i:02d}.ready.json'
                    if ready.exists():
                        try:marker=json.loads(ready.read_text(encoding='utf-8'))
                        except (OSError,ValueError):marker={}
                        if marker.get('token')==token and current!=i:current=i;case_started=time.monotonic()
                    limit=case_started+plan['decode_timeout_seconds'] if case_started is not None else started+plan['setup_timeout_seconds']
                    if time.monotonic()>=limit:timed=True;break
                    try:child.wait(timeout=.25)
                    except subprocess.TimeoutExpired:pass
                if child.poll() is None:
                    if not [i for i in pending if not (target/f'case{i:02d}.json').exists()]:child.wait(timeout=10)
                    else:
                        subprocess.run(['taskkill','/PID',str(child.pid),'/T','/F'],stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL,check=False);child.wait(timeout=10)
            missing=[i for i in pending if not (target/f'case{i:02d}.json').exists()]
            if missing:
                if current is None:raise RuntimeError('Metadata diagnostic setup failure; not an erasure')
                if current==missing[0]:
                    value=dict(case_index=current,plan_sha256=sha(plan_path),received_sha256=plan['cases'][current]['received_sha256'],outcome='erasure_timeout' if timed else 'erasure_native',exit_code=child.returncode)
                    (target/f'case{current:02d}.json').write_text(json.dumps(value,indent=2),encoding='utf-8')
            pending=[i for i in range(12) if not (target/f'case{i:02d}.json').exists()]
        cases=[json.loads((target/f'case{i:02d}.json').read_text(encoding='utf-8')) for i in range(12)]
        value=dict(all_runs_completed=True,plan_sha256=sha(plan_path),source_sha256=sha(__file__),cases=cases,
            decoded_frames=sum(v['outcome']=='decoded_finite' for v in cases),erasure_frames=sum(v['outcome']!='decoded_finite' for v in cases),
            aggregate_quality_means=None,exploratory_only=True,perfect_metadata_airtime_unaccounted=True,paper_baseline_ready=False)
        (run/'stage67_metadata_probe.json').write_text(json.dumps(value,indent=2),encoding='utf-8');print(json.dumps({k:v for k,v in value.items() if k!='cases'},indent=2))
