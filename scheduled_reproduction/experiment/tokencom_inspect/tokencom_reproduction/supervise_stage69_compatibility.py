"""Use the frozen v2 child with explicit result paths and independent deadlines."""
import argparse
import json
import os
import shutil
import subprocess
import sys
import time
from collections import Counter
from pathlib import Path
from cheng_runtime import sha

ROOT = Path(__file__).resolve().parent
RUN = ROOT / 'runs'
TARGET = RUN / 'stage68_cases'
WORKER = ROOT / 'run_stage68_boundary_diagnostic_v2.py'
PLAN = RUN / 'stage68_boundary_plan.json'


def supervise(phase):
    plan = json.loads(PLAN.read_bytes())
    original = json.loads((RUN/'stage68_runtime_overlay.json').read_bytes())
    if sha(WORKER)!=original['runner_sha256'] or sha(PLAN)!=original['science_plan_sha256']:
        raise ValueError('Worker or science plan changed')
    if sha(ROOT/plan['checkpoint_path']) != plan['checkpoint_sha256']:
        raise ValueError('Incompatible checkpoint')
    ids = [c['id'] for c in plan['clean']] if phase=='clean' else [f'case{i:03d}' for i in plan['native_indices']]
    files = [TARGET/f'{phase}_{name}.json' for name in ids]
    if any(p.exists() for p in files) or (TARGET/f'{phase}_worker_ready.json').exists():
        raise FileExistsError('Preserve earlier runs before restarting')
    progress = RUN/f'stage68_{phase}_progress.json'
    if progress.exists():
        raise FileExistsError(progress)
    with (TARGET/f's69_{phase}.stdout.log').open('xb') as out, (TARGET/f's69_{phase}.stderr.log').open('xb') as err:
        proc = subprocess.Popen([sys.executable, str(WORKER), '--child', phase], cwd=ROOT,
                                stdout=out, stderr=err, creationflags=getattr(subprocess,'CREATE_NO_WINDOW',0))
        k = 0
        deadline = time.monotonic()+plan['setup_timeout_seconds']
        current = None
        while proc.poll() is None:
            while k < len(files) and files[k].exists():
                k += 1
            if k<len(files) and current!=k and files[k].with_suffix('.ready.json').exists():
                current = k
                deadline = time.monotonic()+plan['decode_timeout_seconds']
            if time.monotonic()>deadline:
                if os.name=='nt':
                    subprocess.run(['taskkill','/PID',str(proc.pid),'/T','/F'],check=True)
                else:
                    proc.kill()
                proc.wait(timeout=10)
                raise TimeoutError(f'{phase}, {k} results. Investigate as infrastructure failure.')
            try:
                proc.wait(timeout=.2)
            except subprocess.TimeoutExpired:
                pass
        if proc.returncode:
            raise RuntimeError(f'{phase} exited {proc.returncode}, check stderr log')
    rows = [json.loads(p.read_bytes()) for p in files]
    for name, row in zip(ids,rows):
        assert row['id']==name and row['phase']==phase and row['model_state_unchanged']
        assert row['plan_sha256']==sha(PLAN) and row['elapsed_seconds']<plan['decode_timeout_seconds']
        if phase=='clean':
            assert row['reference_exact']
    receipt = dict(phase=phase, complete=True, rows=len(rows), outcomes=dict(Counter(v['outcome'] for v in rows)),
                   supervisor_sha256=sha(__file__), child_sha256=sha(WORKER), plan_sha256=sha(PLAN),
                   worker_exit_code=0, all_model_states_unchanged=True,
                   clean_pixel_hashes_exact=True if phase=='clean' else None,
                   supervisor_change='Select result files by expected coordinate, excluding worker readiness metadata.')
    progress.write_text(json.dumps(receipt,indent=2),encoding='utf-8')
    print(json.dumps(receipt,indent=2),flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('phase',choices=('clean','pass1','pass2'))
    supervise(parser.parse_args().phase)
