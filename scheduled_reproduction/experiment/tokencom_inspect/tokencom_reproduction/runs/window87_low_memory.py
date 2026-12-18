"""Serial generation and scoring for stage 87. Only one model process at a time.

Use a timezone-aware deadline. The existing random seeds, label, model settings,
CPU threads, evaluation conventions and receipt validators are unchanged.
"""
import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import subprocess
import sys
import time

run = Path(__file__).resolve().parent
root = run.parent
ap = argparse.ArgumentParser(description=__doc__)
ap.add_argument('--end-utc', type=datetime.fromisoformat, required=True)
ap.add_argument('--through', type=int, choices=range(1,6), default=5)
ap.add_argument('--log', default='serial87')
a = ap.parse_args()
if a.end_utc.tzinfo is None or not a.log.replace('_','').isalnum():
    ap.error("Use a timezone-aware deadline and a plain log stem.")
end = a.end_utc.timestamp()

def left():
    return int(end-time.time())

def now():
    return datetime.now(timezone.utc).isoformat()

def count():
    return tuple(len(list((run / ("stage87_"+k)).glob("*.json"))) for k in ("cases","scores"))

def worker(log, command, env):
    print(now(),log,"starting",count(),"remaining",left(),flush=True)
    with (run / (a.log+"_"+log+".log")).open("ab") as out:
        p = subprocess.run([sys.executable, "-B","-u",*command], cwd=root,env=env,
                           stdout=out,stderr=subprocess.STDOUT,stdin=subprocess.DEVNULL,
                           creationflags=getattr(subprocess,"CREATE_NO_WINDOW",0))
    if p.returncode:
        raise RuntimeError(log+" failed, inspect log before resuming")
    print(now(),log,"finished",count(),flush=True)

if not 160 <= left() <= 3600:
    ap.error("Specify an end time 160 to 3600 seconds from now.")
lock=run/"stage87_serial_window.lock"
if (run/"stage87_window.lock").exists():
    raise RuntimeError("another inference worker is active")
with lock.open("x") as stream:
    stream.write(str(os.getpid()))
try:
    env=dict(os.environ,PYTHONUTF8="1",OMP_NUM_THREADS="4",MKL_NUM_THREADS="4",OPENBLAS_NUM_THREADS="1")
    local=root/"pretrained/score87_home"
    if (local/".cache/clip/ViT-B-32.pt").is_file():
        env["USERPROFILE"]=str(local)
        env["HOME"]=str(local)
    for n,trial in enumerate((1,2,3,4,0)[:a.through],1):
        if (run/f"stage87_t{trial}_score_summary.json").is_file():
            continue
        previous=count()
        if left()<140:
            break
        if previous[0] < n*240 and left()>210:
            # Leave room for scoring and verifying the unscored cases.
            stop = min(end-185, time.time()+max(20, (left()-65)*0.77))
            worker("draw"+str(trial),["runs/resume87_serial.py","--through",str(n),"--end-utc",
                   datetime.fromtimestamp(stop,timezone.utc).isoformat()],env)
        current=count()
        if current[0]>current[1] and left()>45:
            worker("score"+str(trial),["score_stage87.py"],env)
        if not (run/f"stage87_t{trial}_score_summary.json").is_file():
            break
    print(now(),"Finished serial window",count(),flush=True)
finally:
    lock.unlink()
