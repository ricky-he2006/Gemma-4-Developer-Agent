#!/usr/bin/env python3
"""Wait for the saved E4B service, then run a fresh full DEVELOPMENT matrix."""
import json,subprocess,time,urllib.request
from pathlib import Path
R=Path(__file__).resolve().parents[2]
for i in range(60):
 state=subprocess.check_output(['docker','inspect','vllm-gemma-e4b-v1','--format','{{.State.Status}}'],text=True).strip()
 if state!='running':raise SystemExit('E4B service is '+state)
 try:
  with urllib.request.urlopen('http://127.0.0.1:8000/v1/models',timeout=3) as f:d=json.load(f)
  if any(x['id']=='gemma-4-e4b-it-qat-w4a16-ct' for x in d.get('data',[])):break
 except Exception:pass
 print('waiting for E4B API',i*15,'seconds',flush=True);time.sleep(15)
else:raise SystemExit('E4B readiness timed out; no evaluation started')
cmd=[str(R/'.venv/bin/python'),str(R/'gemma4-swe/scripts/run_provenanced_panel.py'),'--candidate','E4B_full_development_baseline_v1','--base-model','gemma-4-e4b-it-qat-w4a16-ct','--model-path',str(R/'models/gemma-4-E4B-it-qat-w4a16-ct'),'--submission-dir',str(R/'submissions/e4b_base_same_scaffold_v1'),'--container-name','vllm-gemma-e4b-v1','--full-development','--selection-basis','all canonical DEVELOPMENT tasks; model-family baseline; no gold input','--execute']
raise SystemExit(subprocess.run(cmd,cwd=R).returncode)
