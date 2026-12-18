"""Two bounded child processes; preserve complete cases and infrastructure failure attempts."""
import argparse,hashlib,json,os,subprocess,time
from concurrent.futures import ThreadPoolExecutor,wait,FIRST_COMPLETED
from pathlib import Path
p=argparse.ArgumentParser();p.add_argument('--max-minutes',type=float,default=25);args=p.parse_args();assert 0<args.max_minutes<=30
r=Path(__file__).resolve().parent;run=r/'runs';sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
plan_path=run/'stage67_endpoint_plan.json';plan=json.loads(plan_path.read_text(encoding='utf-8'))
for n,h in plan['source_sha256'].items():assert sha(r/n)==h
overlay=json.loads((run/'stage67_runtime_overlay.json').read_text(encoding='utf-8'));assert overlay['base_plan_sha256']==sha(plan_path) and overlay['worker_sha256']==sha(__file__) and overlay['bootstrap_sha256']==sha(r/'stage67_child_bootstrap.py')
for n,h in plan['historical_evidence_sha256'].items():assert sha(run/n)==h
assert sha(r/plan['checkpoint_path'])==plan['checkpoint_sha256']
target=run/'stage67_native';target.mkdir(exist_ok=True);python=r.parents[1]/'cheng_env/Scripts/python.exe';deadline=time.monotonic()+args.max_minutes*60
def execute(index):
    prefix=target/f'case{index:03d}';out=prefix.with_suffix('.json');case=plan['cases'][index]
    if out.exists():
        row=json.loads(out.read_text(encoding='utf-8'));assert row['plan_sha256']==sha(plan_path);return row
    attempt=1
    while Path(str(prefix)+f'.attempt{attempt}.json').exists():attempt+=1
    started=time.monotonic()
    with open(str(prefix)+f'.attempt{attempt}.stdout.log','wb') as stdout,open(str(prefix)+f'.attempt{attempt}.stderr.log','wb') as stderr:
        child=subprocess.Popen([str(python),str(r/'stage67_child_bootstrap.py'),'--case',str(index),'--attempt',str(attempt)],cwd=r,stdout=stdout,stderr=stderr,creationflags=subprocess.CREATE_NO_WINDOW if os.name=='nt' else 0)
        timed_out=False;phase='setup';setup_deadline=time.monotonic()+overlay['setup_timeout_seconds'];decode_deadline=None
        while child.poll() is None:
            ready=prefix.with_suffix('.ready.json')
            if decode_deadline is None and ready.exists():
                try:marker=json.loads(ready.read_text(encoding='utf-8'))
                except (ValueError,OSError):marker={}
                if marker.get('attempt')==attempt and marker.get('plan_sha256')==sha(plan_path):
                    phase='decode';decode_deadline=time.monotonic()+plan['child_timeout_seconds']
            limit=decode_deadline if decode_deadline is not None else setup_deadline
            if time.monotonic()>=limit:
                timed_out=True
                if os.name=='nt':subprocess.run(['taskkill','/PID',str(child.pid),'/T','/F'],stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL,check=False)
                else:child.kill()
                child.wait(timeout=10);break
            try:child.wait(timeout=min(1,max(.01,limit-time.monotonic())))
            except subprocess.TimeoutExpired:pass
        code=child.returncode
    ready_path=prefix.with_suffix('.ready.json');child_path=prefix.with_suffix('.child.json')
    row=dict(case_index=index,plan_sha256=sha(plan_path),received_sha256=case['received_sha256'],elapsed_seconds=time.monotonic()-started,
        exit_code=code,timed_out=timed_out,timeout_phase=phase if timed_out else None,runtime_overlay_sha256=sha(run/'stage67_runtime_overlay.json'),attempt=attempt,metrics=None,child_sha256=plan['source_sha256']['decode_stage67_received.py'])
    if not ready_path.exists() or json.loads(ready_path.read_text(encoding='utf-8')).get('attempt')!=attempt:row['outcome']='infrastructure_failure'
    else:
        ready=json.loads(ready_path.read_text(encoding='utf-8'));assert ready['plan_sha256']==sha(plan_path) and ready['received_sha256']==case['received_sha256']
        row['ready_sha256']=sha(ready_path)
        if timed_out:row['outcome']='erasure_timeout'
        elif code!=0 or not child_path.exists():row['outcome']='erasure_native'
        else:
            value=json.loads(child_path.read_text(encoding='utf-8'));assert value['plan_sha256']==sha(plan_path) and value['received_sha256']==case['received_sha256']
            row.update(outcome=value['outcome'],child_result_sha256=sha(child_path),child_result=value)
    Path(str(prefix)+f'.attempt{attempt}.json').write_text(json.dumps(row,indent=2),encoding='utf-8')
    if row['outcome']=='infrastructure_failure':raise RuntimeError(f'Infrastructure failure at case {index}; not a channel erasure')
    out.write_text(json.dumps(row,indent=2),encoding='utf-8');print(f'Native case={index} outcome={row["outcome"]} seconds={row["elapsed_seconds"]:.2f}',flush=True);return row
pending=[i for i in plan['native_indices'] if not (target/f'case{i:03d}.json').exists()]
with ThreadPoolExecutor(max_workers=overlay['concurrent_children']) as pool:
    running={}
    while pending or running:
        while pending and len(running)<overlay['concurrent_children'] and time.monotonic()<deadline:
            index=pending.pop(0);running[pool.submit(execute,index)]=index
        if not running:break
        done,_=wait(running,return_when=FIRST_COMPLETED)
        for future in done:future.result();del running[future]
files={f'case{i:03d}.json':sha(target/f'case{i:03d}.json') for i in plan['native_indices'] if (target/f'case{i:03d}.json').exists()}
value=dict(plan_sha256=sha(plan_path),worker_sha256=sha(__file__),completed_native_jobs=len(files),expected_native_jobs=len(plan['native_indices']),
    complete=len(files)==len(plan['native_indices']),case_sha256=files,remaining_indices=[i for i in plan['native_indices'] if f'case{i:03d}.json' not in files],no_training=True,no_new_phy=True)
(run/'stage67_native_progress.json').write_text(json.dumps(value,indent=2),encoding='utf-8');print(json.dumps({k:v for k,v in value.items() if k!='case_sha256'}))
