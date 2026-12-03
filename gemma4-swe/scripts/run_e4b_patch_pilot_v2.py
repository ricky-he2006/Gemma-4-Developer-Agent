#!/usr/bin/env python3
"""One bounded E4B SFT pilot: paired baseline -> sanity -> SFT -> internal eval."""
import hashlib,json,os,shutil,subprocess,time,urllib.request
from pathlib import Path
R=Path(__file__).resolve().parents[2];D=R/'gemma4-swe/data/improvement_program_v1/e4b_patch_decision_pilot_v2';J=R/'results/improvement_program_v1/e4b_patch_pilot_v2';J.mkdir(exist_ok=False)
B=R/'results/improvement_program_v1/candidate_E4B_patch_pilot_paired_baseline_v1_20261117T135636Z_e75c9c82';MODEL=R/'models/gemma-4-E4B-it-qat-w4a16-ct';OUT=R/'gemma4-swe/adapters/e4b_patch_decision_pilot_v2_20261117';SUB=R/'submissions/e4b_patch_decision_pilot_v2_20261117';CFG=R/'gemma4-swe/train/config_e4b_patch_decision_pilot_v2.yaml';PYTHON=R/'.venv/bin/python'
def sha(p):
 h=hashlib.sha256()
 with p.open('rb') as f:
  for b in iter(lambda:f.read(4*1024*1024),b''):h.update(b)
 return h.hexdigest()
manifest={'pre_run':True,'created_utc':time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime()),'pipeline':'one_e4b_patch_decision_pilot','model_weight_sha256':sha(MODEL/'model.safetensors'),'dataset_manifest_sha256':sha(D/'dataset_manifest.json'),'gate_sha256':sha(D/'eligibility_gate.json'),'config_sha256':sha(CFG),'script_sha256':sha(Path(__file__)),'paired_baseline_dir':str(B.relative_to(R)),'adapter_output':str(OUT.relative_to(R)),'submission_dir':str(SUB.relative_to(R)),'internal_eval_ids':['fastapi_14301','fastapi_14492','fastapi_14794','fastapi_14361','requests_7315','rich_3894'],'training_diagnostic_ids':['fastapi_11194','rich_3006'],'clean_heldout_evaluation':False,'automatic_hyperparameter_sweep':False};(J/'manifest.pre_run.json').write_text(json.dumps(manifest,indent=2));(J/'pipeline_source.py').write_bytes(Path(__file__).read_bytes())
def status(stage,**kw):
 row={'stage':stage,'utc':time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime()),**kw};(J/'status.json').write_text(json.dumps(row,indent=2));print(json.dumps(row),flush=True)
def run(command,log):
 with (J/log).open('w') as f:subprocess.run([str(x) for x in command],cwd=R,env=env,stdout=f,stderr=subprocess.STDOUT,check=True)
env=os.environ.copy();env.update(LITELLM_LOCAL_MODEL_COST_MAP='True',LITELLM_TELEMETRY='False',OTEL_SDK_DISABLED='true',TOKENIZERS_PARALLELISM='false')
try:
 checks=json.loads((D/'focused_patch_semantics.json').read_text())
 if not checks.get('all_focused_checks_pass'):raise RuntimeError('focused teacher semantic checks failed')
 check_hashes={r['task_id']:r['patch_sha256'] for r in checks['rows'] if r.get('focused_after_pass') and r.get('exact_snapshot_binding')}
 for source in (D/'train').glob('*.json'):
  if source.name=='manifest.json':continue
  record=json.loads(source.read_text())
  if check_hashes.get(record['task_id'])!=record['provenance']['final_patch_sha256']:raise RuntimeError('semantic check not bound to exact training patch')
 status('waiting_for_paired_baseline');start=time.monotonic()
 while not (B/'run_result.finalized.json').exists():
  if time.monotonic()-start>7200:raise RuntimeError('paired baseline did not finalize in 2 hours')
  time.sleep(15)
 base=json.loads((B/'run_result.finalized.json').read_text())
 if base['task_count']!=6 or not all(t['patch_evaluator_same_run'] for t in base['tasks']):raise RuntimeError('paired baseline provenance incomplete')
 # Refuse resource collisions. Never stop or reconfigure an unrelated runtime.
 running=subprocess.check_output(['docker','ps','--format','{{.Names}}'],text=True).splitlines()
 if 'vllm-spark' in running:raise RuntimeError('resource blocked: vllm-spark running; leave it untouched')
 unexpected=[n for n in running if 'vllm' in n and n!='vllm-gemma-e4b-v1']
 if unexpected:raise RuntimeError('resource blocked: unrelated runtime(s): '+', '.join(unexpected))
 status('initialization_sanity')
 if 'vllm-gemma-e4b-v1' in running:subprocess.run(['docker','stop','-t','30','vllm-gemma-e4b-v1'],check=True)
 train=[PYTHON,R/'gemma4-swe/train/train_lora.py','--config',CFG,'--model-path',MODEL,'--data',D/'train','--eligibility-gate',D/'eligibility_gate.json']
 run(train+['--out',str(OUT)+'_sanity','--sanity'],'sanity.log')
 sanity=R/'results/improvement_program_v1/e4b_patch_decision_pilot_v2_sanity.json'
 if not json.loads(sanity.read_text()).get('ok'):raise RuntimeError('initialization sanity did not pass')
 status('training_one_candidate');run(train+['--out',OUT],'training.log')
 if not (OUT/'adapter_model.safetensors').is_file():raise RuntimeError('training did not export weights')
 status('preparing_evaluated_bundle',adapter_sha256=sha(OUT/'adapter_model.safetensors'))
 shutil.copytree(R/'submissions/e4b_base_same_scaffold_v1',SUB);a=SUB/'adapters/swe_lora';a.mkdir(parents=True)
 shutil.copy2(OUT/'adapter_model.safetensors',a/'adapter_model.safetensors');cfg=json.loads((OUT/'adapter_config.json').read_text());cfg['base_model_name_or_path']='google/gemma-4-E4B-it-qat-w4a16-ct';(a/'adapter_config.json').write_text(json.dumps(cfg,indent=2)+'\n')
 p=SUB/'agent.yaml';text=p.read_text();text=text.replace('model: gemma-4-e4b-it-qat-w4a16-ct\n','model: gemma-4-e4b-it-qat-w4a16-ct\nadapter: swe_lora\n');p.write_text(text)
 image=json.loads((R/'results/improvement_program_v1/e4b_runtime_v1/saved_31b_runtime.json').read_text())['Image'];name='vllm-gemma-e4b-patch-pilot-v2';command=['docker','run','-d','--name',name,'--gpus','all','--ipc','host','--security-opt','label=disable','--shm-size','8g','-p','8000:8000','-v',str(MODEL)+':/model:ro','-v',str(a)+':/adapters/swe_lora:ro',image,'/model','--served-model-name','gemma-4-e4b-it-qat-w4a16-ct','--host','0.0.0.0','--port','8000','--gpu-memory-utilization','0.70','--max-model-len','32768','--dtype','bfloat16','--tensor-parallel-size','1','--enable-auto-tool-choice','--tool-call-parser','gemma4','--reasoning-parser','gemma4','--enable-lora','--lora-modules','swe_lora=/adapters/swe_lora','--max-lora-rank','128']
 (J/'candidate_runtime.pre_launch.json').write_text(json.dumps({'command':command,'adapter_sha256':sha(a/'adapter_model.safetensors'),'adapter_config_sha256':sha(a/'adapter_config.json'),'image':image},indent=2));subprocess.run(command,check=True);status('candidate_loading');start=time.monotonic()
 while time.monotonic()-start<900:
  state=subprocess.check_output(['docker','inspect',name,'--format','{{.State.Status}}'],text=True).strip()
  if state!='running':raise RuntimeError('candidate container stopped during startup')
  try:
   with urllib.request.urlopen('http://127.0.0.1:8000/v1/models',timeout=3) as f:m=json.load(f)
   if any(x['id']=='swe_lora' for x in m.get('data',[])):break
  except Exception:pass
  time.sleep(15)
 else:raise RuntimeError('candidate runtime readiness timed out')
 panel=[PYTHON,R/'gemma4-swe/scripts/run_provenanced_panel.py','--base-model','gemma-4-e4b-it-qat-w4a16-ct','--model-path',MODEL,'--adapter',a,'--submission-dir',SUB,'--container-name',name]
 status('evaluating_internal_tool_preservation_acquisition_gates');run(panel+['--candidate','E4B_patch_pilot_internal_v2','--task-ids',*manifest['internal_eval_ids'],'--selection-basis','fixed internal holdouts; compare paired pretraining baseline; no gold input','--execute'],'internal_eval.log')
 status('evaluating_training_signal_diagnostic');run(panel+['--candidate','E4B_patch_pilot_train_signal_v2','--task-ids',*manifest['training_diagnostic_ids'],'--selection-basis','training-task diagnostic only; explicitly not generalization','--execute'],'train_signal_eval.log')
 status('evaluations_complete_pending_scientific_review',adapter_sha256=sha(a/'adapter_model.safetensors'),note='No full DEVELOPMENT expansion, held-out evaluation, or submission before gate review')
except Exception as e:
 status('STOPPED_GATE_OR_RUNTIME_FAILURE',error=str(e));raise
