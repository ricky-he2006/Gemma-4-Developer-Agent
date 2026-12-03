#!/usr/bin/env python3
"""Start isolated official E4B runtime and run the pre-registered DEV panel."""
import hashlib,json,subprocess,sys,time,urllib.request
from pathlib import Path
R=Path(__file__).resolve().parents[2];D=R/'results/improvement_program_v1/e4b_runtime_v1';M=R/'models/gemma-4-E4B-it-qat-w4a16-ct';name='vllm-gemma-e4b-v1'
def sha(p):
 h=hashlib.sha256()
 with p.open('rb') as f:
  for b in iter(lambda:f.read(4*1024*1024),b''):h.update(b)
 return h.hexdigest()
weight=sha(M/'model.safetensors');expected='19d89d2a4b3e401a3eae75ec08ab112810421a036c91d8c8226b686be7fe0c5d'
if weight!=expected:raise SystemExit('Downloaded E4B weight hash mismatch')
old=json.loads((D/'saved_31b_runtime.json').read_text());image=old['Image']
# Refuse to start while another model container owns the intended port/GPU.
for other in ['vllm-gemma','vllm-spark']:
 q=subprocess.run(['docker','inspect',other,'--format','{{.State.Running}}'],capture_output=True,text=True)
 if q.returncode==0 and q.stdout.strip()=='true':raise SystemExit(other+' is running; refusing contention')
command=['docker','run','-d','--name',name,'--gpus','all','--ipc','host','--security-opt','label=disable','--shm-size','8g','-p','8000:8000','-v',str(M)+':/model:ro',image,'/model','--served-model-name','gemma-4-e4b-it-qat-w4a16-ct','--host','0.0.0.0','--port','8000','--gpu-memory-utilization','0.70','--max-model-len','32768','--dtype','bfloat16','--tensor-parallel-size','1','--enable-auto-tool-choice','--tool-call-parser','gemma4','--reasoning-parser','gemma4']
manifest={'pre_run':True,'created_utc':time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime()),'weight_sha256':weight,'files':{p.name:sha(p) for p in sorted(M.iterdir()) if p.is_file()},'container_command':command,'image_id':image,'source_revision':'6cd26aaa2357fb2bad8c51699a7558a4d1a965bb','prior_31b_saved':str(D/'saved_31b_runtime.json'),'script_sha256':sha(Path(__file__))}
p=D/'manifest.runtime_pre_launch.json'
if p.exists():raise SystemExit('Refusing to overwrite existing launch manifest')
p.write_text(json.dumps(manifest,indent=2));subprocess.run(command,check=True);start=time.monotonic()
while time.monotonic()-start<900:
 state=subprocess.check_output(['docker','inspect',name,'--format','{{.State.Status}}'],text=True).strip()
 if state!='running':subprocess.run(['docker','logs','--tail','60',name]);raise SystemExit('E4B startup failed: '+state)
 try:
  with urllib.request.urlopen('http://127.0.0.1:8000/v1/models',timeout=3) as f:models=json.load(f)
  if any(m['id']=='gemma-4-e4b-it-qat-w4a16-ct' for m in models.get('data',[])):break
 except Exception:pass
 print('E4B loading',round(time.monotonic()-start),'seconds',flush=True);time.sleep(15)
else:raise SystemExit('E4B readiness exceeded 15 minutes; preserve container/logs for diagnosis')
(D/'runtime_ready.json').write_text(json.dumps({'ready':True,'startup_seconds':time.monotonic()-start,'models':models},indent=2));print('E4B ready',flush=True)
panel=json.loads((D/'panel.pre_registered.json').read_text())['task_ids']
cmd=[str(R/'.venv/bin/python'),str(R/'gemma4-swe/scripts/run_provenanced_panel.py'),'--candidate','E4B_base_same_scaffold_panel_v1','--base-model','gemma-4-e4b-it-qat-w4a16-ct','--model-path',str(M),'--submission-dir',str(R/'submissions/e4b_base_same_scaffold_v1'),'--container-name',name,'--task-ids',*panel,'--selection-basis','pre-registered known-win and loop/malformed-edit DEVELOPMENT panel; no gold used','--execute']
raise SystemExit(subprocess.run(cmd,cwd=R).returncode)
