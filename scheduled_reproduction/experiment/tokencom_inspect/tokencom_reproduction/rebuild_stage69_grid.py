"""Replay the original fixed training grid in an isolated sibling directory."""
import json
import shutil
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path
from cheng_runtime import sha

root = Path(__file__).resolve().parent
dest = root.parent / 'stage69_rebuild'
plan = root / 'runs/stage66_rate_grid_plan.json'
grid = root / 'runs/stage66_rate_grid.json'
old = json.loads(grid.read_bytes())
spec = json.loads(plan.read_bytes())
if sha(plan) != old['plan_sha256'] or sha(root/'run_stage66_rate_grid.py') != old['script_sha256']:
    raise ValueError('Training identities do not match')
files = {**spec['source_sha256'], **spec['evaluation_manifest_sha256'],
         **{'runs/'+k:v for k,v in spec['historical_evidence_sha256'].items()},
         **{row['path']:row['sha256'] for row in spec['images']+spec['calibration_images']},
         'pretrained/cheng_stock/cheng2020-anchor-1-dad2ebff.pth.tar':spec['stock_weight_sha256'],
         'runs/stage66_rate_grid_plan.json':sha(plan),
         'runs/stage65_native_build.json':sha(root/'runs/stage65_native_build.json')}
if __name__ == '__main__':
    dest.mkdir(exist_ok=False)
    for name, digest in files.items():
        src, out = root/name, dest/name
        if not src.resolve().is_relative_to(root) or not out.resolve().is_relative_to(dest) or sha(src)!=digest:
            raise ValueError(name)
        out.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(src,out)
        assert sha(out)==digest
    record = dict(started_utc=datetime.now(timezone.utc).isoformat(), source_grid_sha256=sha(grid),
                  plan_sha256=sha(plan), original_worker_sha256=old['script_sha256'], files_verified=len(files),
                  checkpoint_targets={a['arm_id']:a['checkpoint_sha256'] for a in old['arms']},
                  restore_rule='Exact SHA-256, all 100 history rows, 10 containers and 10 decoded pixel hashes per arm. Never replace an existing file.',
                  no_reselection=True, script_sha256=sha(__file__))
    with (root/'runs/stage69_recovery_plan.json').open('x', encoding='utf-8') as f:
        json.dump(record,f,indent=2)
    print('Starting isolated original training worker',flush=True)
    subprocess.run([sys.executable,'-u','run_stage66_rate_grid.py','--max-minutes','40'],cwd=dest,check=True)
