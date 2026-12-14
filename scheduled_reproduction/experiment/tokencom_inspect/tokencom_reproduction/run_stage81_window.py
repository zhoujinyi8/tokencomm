"""Resume a bounded number of complete reception trials from the sealed stage81 plan.
Default is read-only. Use --run only when all other stage81 workers are idle.
No model or scorer can be loaded by the planning path.
"""
import argparse
from datetime import datetime,timezone
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time

ROOT=Path(__file__).resolve().parent
RUN=ROOT/'runs'
PLAN=RUN/'stage81_plan.json'
PIN='a9a5ce2b0f58613d9b7f77250c62cf2d9cfbb2fe7bfce9d1d7035e27821fc19e'


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def receipt(c):
    path=RUN/'stage81_cases'/(c['key']+'.json')
    if not path.exists():return False
    r=json.loads(path.read_bytes())
    if not (r['plan_sha256']==PIN and all(r[n]==v for n,v in c.items()) and
            r['array_sha256']==sha(path.with_suffix('.npz')) and r['steps']==r['dropped_steps']>0 and
            (c['seed']!=20261124 or r['changed_vs_historical']==0)):
        raise ValueError('Inspect receipt '+c['key'])
    return True


def targets(cases,trials,existing):
    order=list(dict.fromkeys(c['trial'] for c in cases if c['key'] not in existing))[:trials]
    chosen=[c for c in cases if c['trial'] in order]
    if len(chosen)!=60*len(order):raise ValueError('incomplete trial')
    groups={i:[c for c in chosen if c['seed']==20261124+i and c['key'] not in existing] for i in range(3)}
    return order,groups


def terminate(p):
    if p.poll() is None:
        p.terminate()
        p.wait(timeout=30)


def main(args):
    if sha(PLAN)!=PIN:raise ValueError('altered plan')
    p=json.loads(PLAN.read_bytes())
    launcher=ROOT/'run_stage81_multiseed.py'
    if sha(launcher)!=p['runner_sha256']:raise ValueError('altered model runner')
    cases=p['cases']
    existing={c['key'] for c in cases if receipt(c)}
    order,groups=targets(cases,args.trials,existing)
    print('Saved',len(existing),'next trials',order,'pending per shard',[len(g) for g in groups.values()],flush=True)
    if not args.run or not order:return
    if os.name=='nt':
        status=subprocess.run(['powershell.exe','-NoProfile','-Command',
          "$ErrorActionPreference='Stop'; $n=@(Get-CimInstance Win32_Process -Filter \"Name='python.exe'\" | Where-Object {$_.CommandLine -match 'run_stage81_multiseed[.]py|score_stage81[.]py'}).Count; Write-Output $n"],
          check=True,stdout=subprocess.PIPE,text=True,creationflags=subprocess.CREATE_NO_WINDOW)
        if status.stdout.strip()!='0':raise RuntimeError('Other stage81 process is active')
    deadline=time.monotonic()+args.minutes*60
    jobs={}
    handles=[]
    logprefix=datetime.now(timezone.utc).strftime('stage81_%Y%m%dT%H%M%S')
    lock=RUN/'stage81_window.lock'
    with lock.open('x') as f:f.write(str(os.getpid()))
    try:
        for j,group in groups.items():
            if not group:continue
            output=(RUN/f'{logprefix}_shard{j}.log').open('xb')
            handles.append(output)
            jobs[j]=subprocess.Popen([sys.executable,'-B','-u',str(launcher),'--shard',str(j)],cwd=ROOT,
                    env=dict(os.environ,OMP_NUM_THREADS='4',MKL_NUM_THREADS='4',PYTHONUTF8='1'),
                    stdout=output,stderr=subprocess.STDOUT,stdin=subprocess.DEVNULL,
                    creationflags=(subprocess.CREATE_NO_WINDOW if os.name=='nt' else 0))
        while jobs and time.monotonic()<deadline:
            for j,proc in list(jobs.items()):
                if receipt(groups[j][-1]) and all(map(receipt,groups[j])):
                    terminate(proc)
                    jobs.pop(j)
                    print('Verified planned shard',j,flush=True)
                elif proc.poll() is not None:
                    raise RuntimeError('Incomplete shard '+str(j)+' see '+logprefix)
            if jobs:time.sleep(1)
    finally:
        for proc in jobs.values():terminate(proc)
        for f in handles:f.close()
        lock.unlink()
    saved=sum(receipt(c) for c in cases)
    print('Available',saved,'pending',len(cases)-saved,'score with python -B score_stage81.py',flush=True)


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--run',action='store_true')
    cli.add_argument('--minutes',type=int,choices=range(1,56),default=36,metavar='N')
    cli.add_argument('--trials',type=int,choices=[1,2,3,4,5],default=1)
    main(cli.parse_args())
