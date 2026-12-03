import os,subprocess,time
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
# Wait for the exact owned training process, preserving current-run settings.
while Path('/proc/2214013').exists():time.sleep(15)
with (ROOT/'results/improvement_program_v1/e4b_runtime_v1/reference_64k_memory_probe_v1.log').open('w') as log:
 subprocess.run([str(ROOT/'.venv/bin/python'),str(ROOT/'gemma4-swe/scripts/train_reference_64k_memory_probe_v1.py')],cwd=ROOT,stdout=log,stderr=subprocess.STDOUT,check=True)
