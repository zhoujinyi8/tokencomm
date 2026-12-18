"""Diagnostic bootstrap for the unchanged frozen child implementation."""
import faulthandler,runpy,sys
from pathlib import Path
faulthandler.dump_traceback_later(45,repeat=True)
script=Path(__file__).resolve().parent/'decode_stage67_received.py'
sys.argv[0]=str(script)
runpy.run_path(str(script),run_name='__main__')
