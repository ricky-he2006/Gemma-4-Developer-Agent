#!/usr/bin/env python3
"""Run one nondeployable canary only after current GPU evaluation has finished."""
import hashlib,json,os,subprocess,time
from pathlib import Path
R=Path(__file__).resolve().parents[2];J=R/'results/improvement_program_v1/e4b_single_patch_canary_queue_v1';J.mkdir(exist_ok=False);source=R/'gemma4-swe/scripts/diagnose_e4b_single_patch_canary_v1.py';(J/'manifest.pre_run.json').write_text(json.dumps({'purpose':'single known-correct train patch fitting diagnostic, no exported adapter','script_sha256':hashlib.sha256(source.read_bytes()).hexdigest(),'wait_for':'e4b_mixed_pilot_v1','clean_heldout_used':False,'production_training':False},indent=2));print('queued',J,flush=True)
status=R/'results/improvement_program_v1/e4b_mixed_pilot_v1/status.json';start=time.monotonic()
while time.monotonic()-start<7200:
 current=json.loads(status.read_text())
 if current['stage']=='evaluations_complete_pending_scientific_review':break
 if current['stage']=='STOPPED_GATE_OR_RUNTIME_FAILURE':raise RuntimeError('prior pipeline failure requires review')
 time.sleep(15)
else:raise RuntimeError('prior evaluation did not finish; no runtime changed')
names=subprocess.check_output(['docker','ps','--format','{{.Names}}'],text=True).splitlines();allowed='vllm-gemma-e4b-mixed-v1'
if any('vllm' in n and n!=allowed for n in names):raise RuntimeError('unrelated runtime present; no services changed')
if allowed in names:subprocess.run(['docker','stop','-t','30',allowed],check=True)
try:
 with (J/'canary.log').open('w') as f:subprocess.run([str(R/'.venv/bin/python'),'-u',str(source)],cwd=R,stdout=f,stderr=subprocess.STDOUT,check=True)
 (J/'status.json').write_text(json.dumps({'stage':'diagnostic_complete','weights_exported':False},indent=2))
finally:
 names=subprocess.check_output(['docker','ps','--format','{{.Names}}'],text=True).splitlines()
 if not any('vllm' in n for n in names):subprocess.run(['docker','start','vllm-gemma-e4b-v1'],check=True)
