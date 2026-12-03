from pathlib import Path
import json,hashlib,subprocess,os,sys
R=Path.cwd();out=R/'experiments/exp_G002_nemotron_blend';sub=R/'submissions/exp_G002_nemotron_teacher';model='nvidia/nemotron-3-ultra-550b-a55b'
audit=json.loads((out/'split_audit.json').read_text());ids=audit['dev91'];assert len(ids)==91 and not set(ids)&set(audit['val32'])
def sha(p):
 with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
ps=[]
for c in range(3):
 tasks=ids[c::3];bundle=out/f'teacher_c{c}';bundle.mkdir();snaps={}
 for t in tasks:
  p=R/'gemma-4-developer-agent/snapshots'/f'{t}.tgz';snaps[t]={'path':str(p.relative_to(R)),'sha256':sha(p),'size':p.stat().st_size}
 m={'experiment_id':f'exp_G002_nemotron_dev91_c{c}','pre_run':True,'cloud_provider':'NVIDIA NIM','cloud_model_id':model,'base_model':model,'checkpoint_sha256':None,'cloud_weights_accessible':False,'prompt_sha256':sha(sub/'prompts/system.md'),'agent_config_sha256':sha(sub/'agent.yaml'),'evaluation_config_sha256':sha(sub/'eval_config.yaml'),'task_ids':tasks,'task_snapshots':snaps,'tool_policy_guard':None,'context_compaction':{'compaction_interval':15,'token_threshold':14336,'event_retention_size':5,'overlap_size':2},'configuration_sha256':{str(p.relative_to(sub)):sha(p) for p in sub.rglob('*') if p.is_file()},'runner_sha256':sha(out/'run_teacher_agent.py'),'verification_runtime_sha256':sha(R/'experiments/exp_G001_verify_fix/verification_runtime.py'),'split':'DEVELOPMENT','gold_exposed_to_agent':False}
 manifest=bundle/'manifest.pre_run.json';manifest.write_text(json.dumps(m,indent=2))
 env=dict(os.environ,SUBMISSION_DIR=str(sub),RESULTS_DIR=str(bundle/'results'),GEMMA_MODEL_NAME=model,EXPERIMENT_MANIFEST_PATH=str(manifest),VLLM_API_BASE='https://integrate.api.nvidia.com/v1')
 ps.append(subprocess.Popen([str(R/'.venv/bin/python'),str(out/'run_teacher_agent.py'),*tasks],env=env,stdout=open(bundle/'run.log','w'),stderr=subprocess.STDOUT));print('STARTED',c,len(tasks),flush=True)
codes=[p.wait() for p in ps];print('HARVEST_EXIT_CODES',codes,flush=True);sys.exit(int(any(codes)))
