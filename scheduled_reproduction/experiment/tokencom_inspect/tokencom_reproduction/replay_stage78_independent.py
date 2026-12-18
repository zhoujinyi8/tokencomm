"""Repeat the frozen stage72 worker in new processes, preserving all first-pass artifacts."""
import argparse
import json
import os
import subprocess
import sys
import time
from collections import Counter
from pathlib import Path
import run_stage72_policies as original
from cheng_runtime import sha

RUN=original.RUN
CACHE=RUN/'stage78_cases'
FIRST=original.CACHE
PLAN=RUN/'stage78_replay_plan.json'


def check(ok,why):
    if not ok:
        raise ValueError(why)


def prepare():
    parent=original.authorized()
    audit=original.load(RUN/'stage72_policy_audit.json')
    check(audit['integrity_passed'] and audit['distinct_decodes']==596 and not CACHE.exists(),'first pass')
    original.save(PLAN,dict(stage=78,worker_source_sha256=sha(Path(original.__file__)),wrapper_sha256=sha(Path(__file__)),
         base_plan_sha256=sha(original.PLAN),details_sha256=audit['detail_sha256'],workers=parent['workers'],
         inputs=596,scope='Same inputs, order, checkpoint, backend and thread settings, three independent fresh processes. Compare every outcome, error string, state receipt and finite raw pixel hash. Not independent data or new channel trials.'))


def identity():
    plan=original.load(PLAN)
    check(plan['worker_source_sha256']==sha(Path(original.__file__)) and plan['wrapper_sha256']==sha(Path(__file__))
          and plan['base_plan_sha256']==sha(original.PLAN),'runner identity')
    return plan


def launch():
    meta=identity()
    plan=original.authorized()
    check(sha(RUN/'stage72_policy_details.json')==meta['details_sha256'],'first receipts')
    keys=sorted(original.load(RUN/'stage72_policy_details.json')['receipt_sha256'])
    check(len(keys)==meta['inputs'],'coverage')
    CACHE.mkdir(exist_ok=False)
    live={}
    try:
        for i in range(plan['workers']):
            with (CACHE/f'worker{i}.log').open('xb') as log:
                child=subprocess.Popen([sys.executable,'-B','-u',__file__,'--worker',str(i)],stdout=log,stderr=subprocess.STDOUT,
                                       cwd=original.ROOT,creationflags=getattr(subprocess,'CREATE_NO_WINDOW',0))
            live[i]=[child,keys[i::plan['workers']],-1,time.monotonic()+plan['setup_timeout_seconds']]
        while live:
            for i,(child,group,k,deadline) in list(live.items()):
                code=child.poll()
                j=k
                if j<0 and (CACHE/f'worker{i}.ready').is_file():
                    j=0
                while 0<=j<len(group) and (CACHE/(group[j]+'.json')).is_file():
                    j+=1
                if k!=j:
                    deadline=time.monotonic()+plan['decode_timeout_seconds']
                    live[i][2:]=[j,deadline]
                check(time.monotonic()<deadline,f'deadline on shard {i} at {j}')
                if code is not None:
                    check(code==0 and j==len(group),f'worker {i} failed at {j}')
                    del live[i]
            time.sleep(.25)
    finally:
        for child,*_ in live.values():
            if child.poll() is None:
                child.terminate()
            child.wait(timeout=10)
    print('Repeat complete. Run audit_stage78_independent.py')


if __name__=='__main__':
    cli=argparse.ArgumentParser()
    cli.add_argument('--worker',type=int)
    opt=cli.parse_args()
    if opt.worker is None:
        prepare()
        launch()
    else:
        identity()
        original.CACHE=CACHE
        original.worker(opt.worker)
