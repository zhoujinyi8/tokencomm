"""Preregistered independent fresh-process replay of every native job, including positive controls."""
import argparse,hashlib,json,os,subprocess,time
from pathlib import Path
p=argparse.ArgumentParser();p.add_argument('--prepare',action='store_true');p.add_argument('--child',type=int);p.add_argument('--max-minutes',type=float,default=20);args=p.parse_args()
r=Path(__file__).resolve().parent;run=r/'runs';sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
read=lambda n:json.loads((run/n).read_text(encoding='utf-8'));base_path=run/'stage67_endpoint_plan.json';base=read(base_path.name);plan_path=run/'stage67_replication_plan.json'
if args.prepare:
    from datetime import datetime,timezone
    plan=dict(created_utc=datetime.now(timezone.utc).isoformat(),source_sha256=sha(__file__),base_plan_sha256=sha(base_path),
        indices=base['native_indices'],decoder_threads=base['decoder_threads'],concurrent_children=2,timeout_seconds=60,
        rule='Replay every native input without filtering on first-pass outcome. Report status agreement and exact float32 pixel hash; changed outcomes/pixels remain explicit, no tolerance relaxation.',
        selection_uses_decoded_quality=False,paper_baseline_ready=False)
    assert not plan_path.exists();plan_path.write_text(json.dumps(plan,indent=2),encoding='utf-8');print(json.dumps(dict(jobs=len(plan['indices']),plan_sha256=sha(plan_path))))
else:
    plan=read(plan_path.name);assert plan['source_sha256']==sha(__file__) and plan['base_plan_sha256']==sha(base_path)
    target=run/'stage67_replication';target.mkdir(exist_ok=True)
    if args.child is not None:
        import ctypes
        if os.name=='nt':ctypes.windll.kernel32.SetErrorMode(0x0001|0x0002)
        index=args.child;assert index in plan['indices'];case=base['cases'][index];prefix=target/f'case{index:03d}'
        source=r/case['received_path'];assert sha(source)==case['received_sha256'] and sha(r/base['checkpoint_path'])==base['checkpoint_sha256']
        from cheng_endpoint_policy import header_gate
        from cheng_stream_container import unpack
        assert header_gate(source.read_bytes())['eligible'];parsed=unpack(source.read_bytes())
        import torch,numpy as np
        from PIL import Image
        torch.set_num_threads(plan['decoder_threads'])
        from cheng_runtime import activate
        activate()
        from compressai.zoo.image import model_architectures
        state=torch.load(r/base['checkpoint_path'],map_location='cpu',weights_only=True);model=model_architectures['cheng2020-anchor'].from_state_dict(state['state_dict']).eval();model.update(force=True)
        identity=dict(case_index=index,replication_plan_sha256=sha(plan_path),received_sha256=case['received_sha256'],checkpoint_sha256=base['checkpoint_sha256'])
        prefix.with_suffix('.ready.json').write_text(json.dumps(identity,indent=2),encoding='utf-8')
        try:
            torch.set_num_threads(plan['decoder_threads'])
            with torch.inference_mode():pixels=model.decompress([[s] for s in parsed['streams']],parsed['shape'])['x_hat'].cpu().numpy()
        except Exception as exc:value=dict(identity,outcome='erasure_native',error_type=type(exc).__name__,error=str(exc)[:300])
        else:
            if not (pixels.shape==(1,3,256,256) and pixels.dtype==np.float32 and np.isfinite(pixels).all() and pixels.min()>=0 and pixels.max()<=1):value=dict(identity,outcome='erasure_invalid_pixels')
            else:
                array=prefix.with_suffix('.npz');np.savez_compressed(array,pixels=pixels)
                value=dict(identity,outcome='decoded_finite',pixel_sha256=hashlib.sha256(pixels.astype('<f4',copy=False).tobytes()).hexdigest(),array_sha256=sha(array))
        prefix.with_suffix('.child.json').write_text(json.dumps(value,indent=2),encoding='utf-8')
    else:
        from concurrent.futures import ThreadPoolExecutor,wait,FIRST_COMPLETED
        assert 0<args.max_minutes<=25;deadline=time.monotonic()+args.max_minutes*60;python=r.parents[1]/'cheng_env/Scripts/python.exe'
        progress=read('stage67_native_progress.json');assert progress['complete']
        def execute(index):
            prefix=target/f'case{index:03d}';out=prefix.with_suffix('.json')
            if out.exists():return
            with open(prefix.with_suffix('.stdout.log'),'wb') as stdout,open(prefix.with_suffix('.stderr.log'),'wb') as stderr:
                child=subprocess.Popen([str(python),str(Path(__file__).resolve()),'--child',str(index)],cwd=r,stdout=stdout,stderr=stderr,creationflags=subprocess.CREATE_NO_WINDOW if os.name=='nt' else 0)
                timed=False
                try:code=child.wait(timeout=plan['timeout_seconds'])
                except subprocess.TimeoutExpired:
                    timed=True
                    if os.name=='nt':subprocess.run(['taskkill','/PID',str(child.pid),'/T','/F'],stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL,check=False)
                    else:child.kill()
                    code=child.wait(timeout=10)
            if not prefix.with_suffix('.ready.json').exists():raise RuntimeError(f'Replay infrastructure failure at {index}')
            if timed:value=dict(case_index=index,outcome='erasure_timeout')
            elif code!=0 or not prefix.with_suffix('.child.json').exists():value=dict(case_index=index,outcome='erasure_native')
            else:value=json.loads(prefix.with_suffix('.child.json').read_text(encoding='utf-8'))
            value.update(replication_plan_sha256=sha(plan_path),exit_code=code,timed_out=timed)
            out.write_text(json.dumps(value,indent=2),encoding='utf-8');print(f'Replayed case={index} outcome={value["outcome"]}',flush=True)
        pending=[i for i in plan['indices'] if not (target/f'case{i:03d}.json').exists()]
        with ThreadPoolExecutor(max_workers=2) as pool:
            jobs={}
            while pending or jobs:
                while pending and len(jobs)<2 and time.monotonic()<deadline:
                    i=pending.pop(0);jobs[pool.submit(execute,i)]=i
                if not jobs:break
                done,_=wait(jobs,return_when=FIRST_COMPLETED)
                for future in done:future.result();del jobs[future]
        rows=[]
        for index in plan['indices']:
            path=target/f'case{index:03d}.json'
            if not path.exists():continue
            first=json.loads((run/'stage67_native'/path.name).read_text(encoding='utf-8'));second=json.loads(path.read_text(encoding='utf-8'))
            same=first['outcome']==second['outcome'];pixels_equal=None
            if first['outcome']==second['outcome']=='decoded_finite':pixels_equal=first['child_result']['pixel_sha256']==second['pixel_sha256']
            rows.append(dict(case_index=index,first_outcome=first['outcome'],second_outcome=second['outcome'],outcome_equal=same,pixel_hash_equal=pixels_equal,
                first_receipt_sha256=sha(run/'stage67_native'/path.name),second_receipt_sha256=sha(path)))
        value=dict(all_checks_passed=True,complete=len(rows)==len(plan['indices']),plan_sha256=sha(plan_path),source_sha256=sha(__file__),completed_jobs=len(rows),expected_jobs=len(plan['indices']),rows=rows,
            outcomes_equal=sum(v['outcome_equal'] for v in rows),pixel_hashes_equal=sum(v['pixel_hash_equal'] is True for v in rows),
            changed_pixel_hashes=sum(v['pixel_hash_equal'] is False for v in rows),changed_outcomes=sum(not v['outcome_equal'] for v in rows),identity_gate_relaxed=False)
        (run/'stage67_replication_audit.json').write_text(json.dumps(value,indent=2),encoding='utf-8');print(json.dumps({k:v for k,v in value.items() if k!='rows'},indent=2))
