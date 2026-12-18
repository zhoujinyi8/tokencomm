"""Run fixed stage 87 cases sequentially in one process. Never overlap model copies."""
import argparse
from datetime import datetime, timezone
import os
from pathlib import Path
import sys
import time
run = Path(__file__).resolve().parent
sys.path.insert(0,str(run.parent))
import run_stage87_masks as job

def generate(through, until):
    plan,pin=job.read_plan()
    count=0
    gen=None
    for c in plan["cases"]:
        if c["trial"] not in job.TRIALS[:through]:
            continue
        path=job.OUT/(c["key"]+".json")
        h=job.frame(c)
        if path.exists():
            job.verified_case(path,c,pin,h)
            continue
        if time.time() >= until:
            break
        if gen is None:
            gen=job.base.prior.Generator(plan)
            job.check(str(gen.torch.__version__)==plan["torch_version"], "torch version")
        start=time.monotonic()
        ids,steps,probe=job.generate(gen,c,h.rx,h.mask)
        job.check(probe is None and job.sha(job.PLAN)==pin,"probe or plan changed")
        row=job.record(c,pin,h,ids,steps,None,os.getpid(),time.monotonic()-start)
        row["array_sha256"]=job.store_ids(path.with_suffix(".npz"),ids)
        job.save(path,row)
        count+=1
        print(c["key"],steps,round(row["elapsed_seconds"],3),flush=True)
    print(datetime.now(timezone.utc).isoformat(),"new cases",count,"total",len(list(job.OUT.glob("*.json"))),flush=True)

if __name__=="__main__":
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--through",type=int,choices=range(1,6),required=True)
    ap.add_argument("--end-utc",type=datetime.fromisoformat,required=True)
    a=ap.parse_args()
    if not a.end_utc.tzinfo:ap.error("timezone required")
    lock=run/"stage87_window.lock"
    with lock.open("x") as f:f.write(str(os.getpid()))
    try:
        generate(a.through,a.end_utc.timestamp())
    finally:
        lock.unlink()
