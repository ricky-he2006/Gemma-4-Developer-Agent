#!/usr/bin/env python3
"""Sequential canary validation -> paired prompt-only E4B comparison. No SFT."""
import hashlib,json,os,subprocess,time,urllib.request
from pathlib import Path
R=Path(__file__).resolve().parents[2];D=R/'gemma4-swe/data/improvement_program_v1';J=R/'results/improvement_program_v1/e4b_tool_protocol_ablation_v1';PY=R/'.venv/bin/python';J.mkdir(exist_ok=False);plan_path=D/'e4b_tool_protocol_ablation_v1_plan.json';plan=json.loads(plan_path.read_text());(J/'manifest.pre_run.json').write_text(json.dumps({'plan_sha256':hashlib.sha256(plan_path.read_bytes()).hexdigest(),'script_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),'pipeline':'after_canary_then_fresh_paired_prompt_evaluation','no_training':True,'clean_heldout_used':False},indent=2));(J/'pipeline_source.py').write_bytes(Path(__file__).read_bytes())
def status(stage,**more):
 row={'stage':stage,'utc':time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime()),**more};(J/'status.json').write_text(json.dumps(row,indent=2));print(json.dumps(row),flush=True)
def run(command,log):
 with (J/log).open('w') as f:subprocess.run([str(x) for x in command],cwd=R,stdout=f,stderr=subprocess.STDOUT,check=True)
try:
 status('waiting_for_prior_evaluation_and_canary');start=time.monotonic()
 while time.monotonic()-start<10800:
  q=R/'results/improvement_program_v1/e4b_single_patch_canary_queue_v1/status.json'
  if q.exists() and json.loads(q.read_text()).get('stage')=='diagnostic_complete':break
  time.sleep(15)
 else:raise RuntimeError('canary did not finish; no runtime altered')
 completed=[p for p in (R/'results/improvement_program_v1').glob('e4b_single_patch_canary_*') if (p/'report.json').exists()];assert len(completed)==1,'ambiguous canary run';status('validating_canary_generated_patches');run([PY,R/'gemma4-swe/scripts/verify_single_patch_canary_v1.py',completed[0]],'canary_validation.log')
 names=subprocess.check_output(['docker','ps','--format','{{.Names}}'],text=True).splitlines()
 if 'vllm-gemma-e4b-v1' not in names or any('vllm' in n and n!='vllm-gemma-e4b-v1' for n in names):raise RuntimeError('equivalent unadapted E4B runtime not exclusively available')
 status('waiting_for_base_E4B_ready');start=time.monotonic()
 while time.monotonic()-start<900:
  try:
   with urllib.request.urlopen('http://127.0.0.1:8000/v1/models',timeout=5) as response:models=json.load(response)
   if any(m['id']=='gemma-4-e4b-it-qat-w4a16-ct' for m in models['data']) and not any(m['id']=='swe_lora' for m in models['data']):break
  except Exception:pass
  time.sleep(10)
 else:raise RuntimeError('base E4B not ready')
 common=[PY,R/'gemma4-swe/scripts/run_provenanced_panel.py','--base-model','gemma-4-e4b-it-qat-w4a16-ct','--model-path',R/'models/gemma-4-E4B-it-qat-w4a16-ct','--container-name','vllm-gemma-e4b-v1','--task-ids',*plan['task_ids'],'--selection-basis',plan['selection_basis'],'--execute']
 status('evaluating_fresh_control');run(common+['--candidate','E4B_tool_protocol_control_v1','--submission-dir',R/plan['baseline_scaffold']],'control.log')
 status('evaluating_prompt_treatment');run(common+['--candidate','E4B_tool_protocol_treatment_v1','--submission-dir',R/plan['treatment_scaffold']],'treatment.log')
 status('paired_evaluation_complete_pending_review',note='No expanded-bank training or final held-out evaluation started')
except Exception as error:status('STOPPED',error=str(error));raise
