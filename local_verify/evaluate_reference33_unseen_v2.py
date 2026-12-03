"""Fresh paired autonomous evaluation on five untrained DEVELOPMENT tasks."""
import hashlib,json,shutil,subprocess,time,urllib.request
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'results/improvement_program_v1/reference33_unseen_eval_v2'
OUT.mkdir(exist_ok=False)
PY=ROOT/'.venv/bin/python'
training=ROOT/'results/improvement_program_v1/e4b_reference_resume640_chunked_v1'
assert (training/'result.json').exists()
source=training/'diagnostic_adapter'
submission=ROOT/'submissions/e4b_reference33_evaluation_v2'
shutil.copytree(ROOT/'submissions/e4b_base_same_scaffold_v1',submission)
shutil.copytree(source,submission/'adapters/swe_lora')
p=submission/'agent.yaml';text=p.read_text();text=text.replace('model: gemma-4-e4b-it-qat-w4a16-ct','model: gemma-4-e4b-it-qat-w4a16-ct\nadapter: swe_lora');p.write_text(text)
adapter=submission/'adapters/swe_lora'
manifest=json.loads((ROOT/'results/improvement_program_v1/e4b_reference_full_32k_v2_checkpointed/manifest.pre_run.json').read_text())
tasks=manifest['evaluation_task_ids'];assert not set(tasks)&set(manifest['train_task_ids'])
name='vllm-gemma-reference33-eval-v2'
running=subprocess.check_output(['docker','ps','--format','{{.Names}}'],text=True).splitlines();assert name not in running,'Owned evaluation runtime already exists'
image=json.loads(subprocess.check_output(['docker','inspect','vllm-gemma-e4b-v1']))[0]['Image']
command=['docker','run','-d','--name',name,'--gpus','all','--ipc','host','--security-opt','label=disable','--shm-size','8g','-p','8002:8000','-v',str(ROOT/'models/gemma-4-E4B-it-qat-w4a16-ct')+':/model:ro','-v',str(adapter)+':/adapters/swe_lora:ro',image,'/model','--served-model-name','gemma-4-e4b-it-qat-w4a16-ct','--host','0.0.0.0','--port','8000','--gpu-memory-utilization','0.25','--max-model-len','32768','--dtype','bfloat16','--tensor-parallel-size','1','--enable-auto-tool-choice','--tool-call-parser','gemma4','--reasoning-parser','gemma4','--enable-lora','--lora-modules','swe_lora=/adapters/swe_lora','--max-lora-rank','8']
(OUT/'manifest.pre_run.json').write_text(json.dumps({'task_ids':tasks,'training_task_ids':manifest['train_task_ids'],'adapter_sha256':hashlib.sha256((adapter/'adapter_model.safetensors').read_bytes()).hexdigest(),'runtime_command':command,'clean_six_used':False,'paired_same_runtime':True,'shared_gpu_with_unrelated_runtime':True,'timing_results_require_contention_review':True},indent=2))
def status(stage):(OUT/'status.json').write_text(json.dumps({'stage':stage,'timestamp':time.time()}))
status('loading_runtime');subprocess.run(command,check=True)
for _ in range(180):
 try:
  with urllib.request.urlopen('http://127.0.0.1:8002/v1/models',timeout=3) as response:models=json.load(response)
  if 'swe_lora' in {m['id'] for m in models['data']}:break
 except Exception:pass
 time.sleep(5)
else:raise RuntimeError('Runtime did not become ready')
common=[str(PY),str(ROOT/'gemma4-swe/scripts/run_provenanced_panel.py'),'--base-model','gemma-4-e4b-it-qat-w4a16-ct','--model-path',str(ROOT/'models/gemma-4-E4B-it-qat-w4a16-ct'),'--container-name',name,'--server-port','8002','--task-ids',*tasks,'--selection-basis','Reserved DEVELOPMENT tasks excluded from reference33 SFT; paired same runtime','--execute']
for phase,scaffold in [('control',ROOT/'submissions/e4b_base_same_scaffold_v1'),('trained',submission)]:
 status('evaluating_'+phase);args=common+['--candidate','E4B_reference33_unseen_v2_'+phase+'_v1','--submission-dir',str(scaffold)]
 if phase=='trained':args+=['--adapter',str(adapter)]
 with (OUT/(phase+'.log')).open('w') as log:subprocess.run(args,cwd=ROOT,stdout=log,stderr=subprocess.STDOUT,check=True)
status('paired_panel_complete_pending_review')
