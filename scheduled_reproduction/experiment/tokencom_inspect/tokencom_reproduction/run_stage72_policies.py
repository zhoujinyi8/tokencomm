"""Replay each unique received payload once, gated by clean pixel compatibility."""
import argparse
import ctypes
import importlib.util
import json
import os
from pathlib import Path
import subprocess
import sys
import time
from datetime import datetime, timezone

from cheng_runtime import activate, sha

ROOT = Path(__file__).resolve().parent
RUN = ROOT / 'runs'
PLAN = RUN / 'stage72_plan.json'
CACHE = RUN / 'stage72_cases'
SOURCE = RUN / 'stage70_header_manifest.json'
ORIGINAL = RUN / 'stage68_boundary_plan.json'
BUILD = RUN / 'stage68_native_build.json'


def require(test, why):
    if not test:
        raise ValueError(why)


def save(path, data):
    with path.open('x', encoding='utf8') as f:
        json.dump(data, f, indent=2, allow_nan=False)


def load(path):
    return json.loads(path.read_bytes())


def inputs():
    from audit_stage72_policies import inventory
    manifest, frozen, _, groups = inventory()
    build = load(BUILD)
    require(sha(BUILD)==frozen['build_sha256'] and sha(build['output'])==build['binary_sha256'], 'backend')
    require(sha(ROOT/frozen['checkpoint_path'])==frozen['checkpoint_sha256'], 'checkpoint')
    require(len(groups)==596 and manifest=='6404485ee0d2325630aa63058b9fbcd6a5cfd9b4b8c8270e16f531d8de2abff6', 'inventory')
    return frozen, build, {h:ROOT/g[0][2]['received_path'] for h,g in sorted(groups.items())}


def prepare(workers):
    frozen, build, paths = inputs()
    require(1<=workers<=4, 'worker count')
    save(PLAN, dict(created_utc=datetime.now(timezone.utc).isoformat(), stage=72,
        manifest_sha256=sha(SOURCE), backend_sha256=build['binary_sha256'],
        checkpoint_sha256=frozen['checkpoint_sha256'], compatibility_plan_sha256=sha(ORIGINAL),
        runner_sha256=sha(__file__), audit_sha256=sha(ROOT/'audit_stage72_policies.py'),
        setup_threads=1, decoder_threads=4, workers=workers, setup_timeout_seconds=360,
        decode_timeout_seconds=60, coordinates=900, unique_inputs=len(paths), order='sorted SHA256, strided shards',
        eligibility='Require 110/110 original clean pixel hashes. Bounded decoder only. Independent worker from stage68.',
        endpoints='All 300 coordinates per policy. Count erasures. Report PSNR on finite outputs and common support only.',
        limitations='Development data. Reused equal bytes inside a single pass are not independent repeats. No paper baseline claim.'))
    print('Prepared',len(paths),'unique inputs',flush=True)


def authorized():
    plan = load(PLAN)
    clean = load(RUN/'stage68_clean_progress.json')
    require(plan['runner_sha256']==sha(__file__) and plan['manifest_sha256']==sha(SOURCE)
            and plan['audit_sha256']==sha(ROOT/'audit_stage72_policies.py'), 'pinned sources')
    require(sha(ORIGINAL)==plan['compatibility_plan_sha256']==clean['plan_sha256']
            and clean['rows']==110 and clean['complete'] and clean['clean_pixel_hashes_exact']
            and clean['all_model_states_unchanged'] and clean['worker_exit_code']==0, 'clean gate')
    for row in load(ORIGINAL)['clean']:
        result = load(RUN/'stage68_cases'/('clean_'+row['id']+'.json'))
        require(result['pixel_sha256']==row['expected_pixel_sha256'] and result['reference_exact']
                and result['input_sha256']==row['sha256'] and result['backend_sha256']==plan['backend_sha256'], row['id'])
    return plan


def worker(index):
    if os.name=='nt':
        ctypes.windll.kernel32.SetErrorMode(3)
    plan = authorized()
    frozen, build, paths = inputs()
    require(0<=index<plan['workers'] and plan['backend_sha256']==build['binary_sha256']
            and plan['checkpoint_sha256']==frozen['checkpoint_sha256'], 'worker identity')
    _, _, compressai = activate()
    spec = importlib.util.spec_from_file_location('ans_bound68', build['output'])
    bounded = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(bounded)
    sys.modules['compressai.ans'] = compressai.ans = bounded
    import torch
    import numpy as np
    from hashlib import sha256
    from cheng_stream_container import unpack
    torch.set_num_threads(plan['setup_threads'])
    from compressai.zoo.image import model_architectures
    import compressai.models.google as google
    google.RansDecoder = bounded.RansDecoder
    google.BufferedRansEncoder = bounded.BufferedRansEncoder
    state = torch.load(ROOT/frozen['checkpoint_path'],map_location='cpu',weights_only=True)['state_dict']
    model = model_architectures['cheng2020-anchor'].from_state_dict(state).eval()
    model.update(force=True)
    def identical():
        return all(torch.equal(v,state[k]) for k,v in model.state_dict().items())
    require(identical() and isinstance(model.entropy_bottleneck.entropy_coder._decoder,bounded.RansDecoder), 'activation')
    shard = list(paths)[index::plan['workers']]
    identity = dict(pid=os.getpid(), shard=index, plan_sha256=sha(PLAN),
                    checkpoint_sha256=plan['checkpoint_sha256'], backend_sha256=plan['backend_sha256'])
    save(CACHE/f'worker{index}.ready',identity)
    for n,h in enumerate(shard,1):
        raw = paths[h].read_bytes()
        require(sha256(raw).hexdigest()==h, h)
        parsed = unpack(raw)
        row = dict(identity,received_sha256=h)
        save(CACHE/(h+'.started'),row)
        start = time.monotonic()
        torch.set_num_threads(plan['decoder_threads'])
        try:
            with torch.inference_mode():
                pixels = model.decompress([[s] for s in parsed['streams']],parsed['shape'])['x_hat'].cpu().numpy()
        except RuntimeError as exc:
            reason = str(exc)[:320]
            tag = reason.partition(':')[0]
            row.update(outcome=tag if tag in {'boundary_eof','boundary_bypass_width','boundary_format'} else 'native_exception',error=reason)
        else:
            valid = pixels.shape==(1,3,256,256) and np.isfinite(pixels).all() and pixels.min()>=0 and pixels.max()<=1
            row['outcome'] = 'decoded_finite' if valid else 'invalid_pixels'
            if valid:
                path = CACHE/(h+'.npz')
                with path.open('xb') as dest:
                    np.savez_compressed(dest,pixels=pixels)
                row.update(pixel_sha256=sha256(pixels.astype('<f4',copy=False).tobytes()).hexdigest(),array_sha256=sha(path))
        require(identical(),'model drift')
        elapsed = time.monotonic()-start
        row.update(model_state_unchanged=True,elapsed_seconds=elapsed)
        save(CACHE/(h+'.json'),row)
        require(elapsed<plan['decode_timeout_seconds'],'case deadline')
        print(index,n,len(shard),row['outcome'],round(elapsed,3),flush=True)


def supervise():
    plan = authorized()
    _, _, paths = inputs()
    CACHE.mkdir(exist_ok=False)
    running = {}
    try:
        for i in range(plan['workers']):
            with (CACHE/f'worker{i}.log').open('xb') as log:
                proc = subprocess.Popen([sys.executable,'-u',__file__,'--worker',str(i)],cwd=ROOT,
                                        stdout=log,stderr=subprocess.STDOUT,creationflags=getattr(subprocess,'CREATE_NO_WINDOW',0))
            running[i] = [proc,list(paths)[i::plan['workers']],0,time.monotonic()+plan['setup_timeout_seconds']]
        while running:
            for i,(proc,group,j,deadline) in list(running.items()):
                code = proc.poll()
                k = j
                while k<len(group) and (CACHE/(group[k]+'.json')).exists():
                    k += 1
                if k!=j or (k==0 and (CACHE/f'worker{i}.ready').exists() and deadline-time.monotonic()>plan['decode_timeout_seconds']):
                    deadline = time.monotonic()+plan['decode_timeout_seconds']
                    running[i][2:] = [k,deadline]
                require(time.monotonic()<deadline,f'Timeout in shard {i}, {k} saved')
                if code is not None:
                    require(code==0 and k==len(group),f'Shard {i} exited {code} after {k} cases')
                    del running[i]
            time.sleep(.25)
    finally:
        for proc,*_ in running.values():
            if proc.poll() is None:
                proc.terminate()
            proc.wait(timeout=10)
    receipts = [load(CACHE/(h+'.json')) for h in paths]
    require(all(r['plan_sha256']==sha(PLAN) and r['received_sha256']==h for h,r in zip(paths,receipts)), 'incomplete')
    require(len({r['pid'] for r in receipts})==plan['workers'], 'process identity')
    print(len(receipts),'receipts; run audit_stage72_policies.py after stage68 audit')


if __name__=='__main__':
    cli = argparse.ArgumentParser()
    mode = cli.add_mutually_exclusive_group(required=True)
    mode.add_argument('--prepare',action='store_true')
    mode.add_argument('--worker',type=int)
    mode.add_argument('--run',action='store_true')
    cli.add_argument('--workers',type=int,default=3)
    opt = cli.parse_args()
    if opt.prepare:
        prepare(opt.workers)
    elif opt.worker is not None:
        worker(opt.worker)
    else:
        supervise()
