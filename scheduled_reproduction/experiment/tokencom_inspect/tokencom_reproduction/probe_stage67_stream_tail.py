"""Mechanism-only tail sensitivity, with one corrupt input and a same-image clean control."""
import argparse,hashlib,json,os,subprocess
from pathlib import Path
p=argparse.ArgumentParser();p.add_argument('--prepare',action='store_true');p.add_argument('--child-case',type=int);args=p.parse_args()
r=Path(__file__).resolve().parent;run=r/'runs';sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
read=lambda n:json.loads((run/n).read_text(encoding='utf-8'));base=read('stage67_endpoint_plan.json');target=run/'stage67_tail_probe';target.mkdir(exist_ok=True);plan_path=run/'stage67_tail_plan.json'
if args.prepare:
    from datetime import datetime,timezone
    corrupt=next(v for v in base['cases'] if v['image_index']==0 and v['trial']==0 and v['snr_db']==9.)
    clean=next(v for v in base['cases'] if v['case_index']==base['positive_control_indices'][0]);assert clean['image_index']==0 and clean['byte_exact']
    value=dict(created_utc=datetime.now(timezone.utc).isoformat(),source_sha256=sha(__file__),base_plan_sha256=sha(run/'stage67_endpoint_plan.json'),
        indices=[corrupt['case_index'],clean['case_index']],variants=['unaltered','append_zero','append_55'],suffix_bytes_per_stream=8192,decoder_threads=4,
        selection='Post-hoc mechanism probe of previously observed same-input discrepancy: fixed image0/trial0/9dB, plus same-image clean positive control. No performance estimation.',
        hypothesis='Compare suffix perturbations beyond received entropy bytes; this can guide stream-exhaustion investigation but does not uniquely identify a root cause or repair the receiver.',
        original_received_bytes_overwritten=False,child_total_timeout_seconds=360,quality_curve_claim=False,paper_baseline_ready=False)
    assert not plan_path.exists();plan_path.write_text(json.dumps(value,indent=2),encoding='utf-8');print(json.dumps(value,indent=2))
else:
    plan=read(plan_path.name);assert plan['source_sha256']==sha(__file__) and plan['base_plan_sha256']==sha(run/'stage67_endpoint_plan.json')
    if args.child_case is not None:
        import ctypes
        if os.name=='nt':ctypes.windll.kernel32.SetErrorMode(0x0001|0x0002)
        import torch,numpy as np
        from cheng_runtime import activate
        from cheng_stream_container import unpack
        activate();torch.set_num_threads(1)
        from compressai.zoo.image import model_architectures
        checkpoint=r/base['checkpoint_path'];assert sha(checkpoint)==base['checkpoint_sha256']
        state=torch.load(checkpoint,map_location='cpu',weights_only=True)['state_dict'];model=model_architectures['cheng2020-anchor'].from_state_dict(state).eval();model.update(force=True)
        index=args.child_case;assert index in plan['indices'];case=base['cases'][index];path=r/case['received_path'];assert sha(path)==case['received_sha256'];parsed=unpack(path.read_bytes())
        for variant in plan['variants']:
            suffix={'unaltered':b'','append_zero':bytes(plan['suffix_bytes_per_stream']),'append_55':bytes([0x55])*plan['suffix_bytes_per_stream']}[variant]
            streams=[s+suffix for s in parsed['streams']];assert all(v[:len(s)]==s for v,s in zip(streams,parsed['streams']))
            torch.set_num_threads(plan['decoder_threads']);identity=dict(primary_case_index=index,variant=variant,plan_sha256=sha(plan_path),
                received_sha256=case['received_sha256'],checkpoint_sha256=base['checkpoint_sha256'],original_entropy_prefix_unchanged=True,
                suffix_bytes_per_stream=len(suffix),worker_pid=os.getpid())
            try:
                with torch.inference_mode():pixels=model.decompress([[s] for s in streams],parsed['shape'])['x_hat'].cpu().numpy()
            except Exception as exc:value=dict(identity,outcome='native_exception',error_type=type(exc).__name__)
            else:
                if not (pixels.shape==(1,3,256,256) and np.isfinite(pixels).all() and pixels.min()>=0 and pixels.max()<=1):value=dict(identity,outcome='invalid_pixels')
                else:
                    array=target/f'case{index}_{variant}.npz';np.savez_compressed(array,pixels=pixels)
                    value=dict(identity,outcome='decoded_finite',pixel_sha256=hashlib.sha256(pixels.astype('<f4',copy=False).tobytes()).hexdigest(),array_sha256=sha(array))
            assert all(torch.equal(v,state[k]) for k,v in model.state_dict().items());value['model_state_unchanged']=True
            (target/f'case{index}_{variant}.json').write_text(json.dumps(value,indent=2),encoding='utf-8');print(json.dumps(value),flush=True)
    else:
        from concurrent.futures import ThreadPoolExecutor
        python=r.parents[1]/'cheng_env/Scripts/python.exe'
        def execute(index):
            with open(target/f'case{index}.stdout.log','wb') as stdout,open(target/f'case{index}.stderr.log','wb') as stderr:
                child=subprocess.Popen([str(python),str(Path(__file__).resolve()),'--child-case',str(index)],cwd=r,stdout=stdout,stderr=stderr,creationflags=subprocess.CREATE_NO_WINDOW if os.name=='nt' else 0)
                try:code=child.wait(timeout=plan['child_total_timeout_seconds'])
                except subprocess.TimeoutExpired:
                    subprocess.run(['taskkill','/PID',str(child.pid),'/T','/F'],stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL,check=False);child.wait(timeout=10);raise RuntimeError('Tail mechanism diagnostic timed out; no quality inference')
            assert code==0,f'Diagnostic process failure for {index}'
        with ThreadPoolExecutor(max_workers=2) as pool:list(pool.map(execute,plan['indices']))
        rows=[json.loads((target/f'case{i}_{v}.json').read_text(encoding='utf-8')) for i in plan['indices'] for v in plan['variants']]
        value=dict(all_runs_completed=True,plan_sha256=sha(plan_path),source_sha256=sha(__file__),rows=rows,primary_received_files_unchanged=True,aggregate_quality_means=None,
            no_receiver_repair_or_performance_claim=True,post_hoc_mechanism_diagnostic_only=True,paper_baseline_ready=False)
        (run/'stage67_tail_probe.json').write_text(json.dumps(value,indent=2),encoding='utf-8');print(json.dumps({k:v for k,v in value.items() if k!='rows'},indent=2))
