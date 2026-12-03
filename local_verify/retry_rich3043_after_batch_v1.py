import json
import subprocess
import time
import urllib.request
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
status = ROOT/'results/improvement_program_v1/nemotron_reference_teacher_bank_v1/status.json'
# Avoid mixing proxy logs with another task. Existing batch uses the fixed
# shared driver for subsequent tasks, and this replay waits for its release.
while True:
    stage = json.loads(status.read_text())['stage']
    if stage != 'running':
        try:
            urllib.request.urlopen('http://127.0.0.1:8900/health', timeout=2)
        except Exception:
            break
    time.sleep(10)
driver = ROOT/'results/improvement_program_v1/nemotron_reference_teacher_bank_v1/rich_3043/driver.py'
subprocess.run([str(ROOT/'.venv/bin/python'), str(driver), '--task','rich_3043','--run','--max-minutes','8','--max-tool-calls','40','--process-timeout-seconds','660','--selection-gold-informed'],cwd=ROOT,check=True)
