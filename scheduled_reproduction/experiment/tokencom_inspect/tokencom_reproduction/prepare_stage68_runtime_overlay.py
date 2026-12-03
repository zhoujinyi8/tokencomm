"""Explicitly bind eagerly imported google.py decoder aliases to the alternate module."""
import hashlib,json,shutil
from pathlib import Path
from datetime import datetime,timezone
r=Path(__file__).resolve().parent;run=r/'runs'
sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
original=r/'run_stage68_boundary_diagnostic.py';plan=run/'stage68_boundary_plan.json'
v=json.loads(plan.read_text(encoding='utf-8'));assert v['runner_sha256']==sha(original)
text=original.read_text(encoding='utf-8')
old="assert plan['runner_sha256']==sha(__file__) and"
assert text.count(old)==1
text=text.replace(old,"assert plan['runner_sha256']==sha(r/'run_stage68_boundary_diagnostic.py') and read('stage68_runtime_overlay.json')['runner_sha256']==sha(__file__) and")
old='    assert google.RansDecoder is bounded.RansDecoder'
assert text.count(old)==1
text=text.replace(old,'    google.RansDecoder=bounded.RansDecoder\n    google.BufferedRansEncoder=bounded.BufferedRansEncoder\n'+old)
output=r/'run_stage68_boundary_diagnostic_v2.py';assert not output.exists();output.write_text(text,encoding='utf-8')
archive=run/'stage68_startup_attempt1';archive.mkdir(exist_ok=False)
assert not list((run/'stage68_cases').glob('*.json')),'Attempt 1 must have produced no model results'
for path in (run/'stage68_cases').glob('*.log'):shutil.move(str(path),str(archive/path.name))
receipt=dict(created_utc=datetime.now(timezone.utc).isoformat(),science_plan_sha256=sha(plan),original_runner_sha256=sha(original),runner_sha256=sha(output),
 reason='CompressAI eagerly imports google.py before runtime alias substitution. Attempt 1 failed its backend-identity assertion before any model result; explicitly bind the already imported decoder and encoder aliases to the alternate diagnostic module.',
 attempt1_model_results=0,attempt1_worker_exit_code=1,owned_process_tree_stopped=False,attempt1_exited_before_stop_attempt=True,science_policy_changed=False,clean_acceptance_changed=False,decoder_deadlines_changed=False)
(run/'stage68_runtime_overlay.json').write_text(json.dumps(receipt,indent=2),encoding='utf-8');print(json.dumps(receipt,indent=2))
