"""Restore only verified checkpoint bytes, run clean compatibility and then two independent passes."""
import json
import subprocess
import sys
from pathlib import Path
from cheng_runtime import sha

root = Path(__file__).resolve().parent
run = root/'runs'
if __name__ == '__main__':
    subprocess.run([sys.executable, 'verify_stage69_recovery.py'], check=True, cwd=root)
    recovery = json.loads((run/'stage69_recovery_audit.json').read_bytes())
    if not recovery['selected_arm_restored']:
        raise ValueError('No selected checkpoint with exact historical identity')
    for phase in ('clean', 'pass1', 'pass2'):
        progress = run/f'stage68_{phase}_progress.json'
        if not progress.exists():
            subprocess.run([sys.executable, '-u', 'supervise_stage69_compatibility.py', phase], cwd=root, check=True)
        record = json.loads(progress.read_bytes())
        assert record['plan_sha256']==sha(run/'stage68_boundary_plan.json') and record['complete']
        if phase=='clean':
            assert record['rows']==110 and record['clean_pixel_hashes_exact']
    for args in [['audit_stage68_boundary_diagnostic.py'], ['audit_stage71_receiver.py','--bounded']]:
        subprocess.run([sys.executable, *args],cwd=root,check=True)
