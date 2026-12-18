"""Run the saved diagnostics, then score once the paired receiver evidence exists.

This helper never regenerates the plan or overwrites a partial worker directory.
It can also audit a previously completed run. Launch with the primary Python.
"""
from pathlib import Path
import json
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parent
RUN = ROOT/'runs'
CHENG = ROOT.parents[1]/'cheng_env/Scripts/python.exe'


def load(p):
    return json.loads(p.read_bytes())


def call(executable,*args):
    print('Starting',*args,flush=True)
    subprocess.run([str(executable),'-B','-u',*args],cwd=ROOT,check=True)


def main():
    plan = load(RUN/'stage72_plan.json')
    gate = load(RUN/'stage68_clean_progress.json')
    if not (gate['rows']==110 and gate['clean_pixel_hashes_exact'] and gate['complete']):
        raise RuntimeError('Clean gate incomplete')
    cache = RUN/'stage72_cases'
    if not cache.exists():
        call(CHENG,'run_stage72_policies.py','--run')
    elif len(list(cache.glob('*.json')))!=plan['unique_inputs']:
        raise RuntimeError('Check existing worker logs and preserve partial results')
    for path in (RUN/'stage68_boundary_audit.json',RUN/'stage71_bounded_comparison.json'):
        if not path.is_file():
            raise RuntimeError('Wait for both stage68 passes and stage71, then rerun this helper')
    call(sys.executable,'verify_stage71_progress.py','--require-complete')
    call(sys.executable,'audit_stage72_policies.py')
    call(sys.executable,'evaluate_stage74_perceptual.py','--coverage-only')
    if not (RUN/'stage74_perceptual.json').exists():
        call(sys.executable,'evaluate_stage74_perceptual.py')
    print('Completed paired audit and perceptual scores',flush=True)


if __name__=='__main__':
    main()
