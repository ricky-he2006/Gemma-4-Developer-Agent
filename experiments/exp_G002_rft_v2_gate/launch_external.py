import subprocess,os,json,hashlib,glob,datetime
from pathlib import Path
R=Path.cwd();O=R/'experiments/exp_G002_rft_v2_gate';rows=[json.loads(l) for l in (O/'repo_disjoint_tasks.jsonl').read_text().splitlines()];assert len(rows)==16
checks=json.loads((O/'environment_check_results.json').read_text());assert len(checks)==16 and all(x['gold_patch_passed'] for x in checks),'oracle environment must pass'
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
procs=[]
for policy,adapter in [('rft','exp_G002_rft_v2'),('onpolicy','e4b_onpolicy_v2')]:
 sub=R/f'submissions/exp_repo16_{policy}'
 for c in range(3):
  tasks=rows[c::3];out=O/f'results_{policy}_c{c}';manifest=O/f'manifest_{policy}_c{c}.json';assert not out.exists()
  d={'experiment_id':f'repo16_{policy}_c{c}','pre_run':True,'created_utc':datetime.datetime.now(datetime.timezone.utc).isoformat(),'base_model':'gemma-4-e4b-it-qat-w4a16-ct','adapter_sha256':sha(R/f'adapters/{adapter}/adapter_model.safetensors'),'prompt_sha256':{str(p.relative_to(sub)):sha(p) for p in (sub/'prompts').glob('*')},'agent_config_sha256':sha(sub/'agent.yaml'),'evaluation_config_sha256':sha(sub/'eval_config.yaml'),'task_ids':[r['instance_id'] for r in tasks],'task_snapshots':{r['instance_id']:{'sha256':sha(R/'results/swesmith_distill/snapshots'/f'{r["instance_id"]}.tgz')} for r in tasks},'runner_sha256':sha(O/'run_external.py'),'corpus':'SWE-smith (not SWE-bench Verified/Lite)','six_tools_only':True,'tool_policy_guard':None}
  manifest.write_text(json.dumps(d,indent=2));env={**os.environ,'SUBMISSION_DIR':str(sub),'RESULTS_DIR':str(out),'GEMMA_MODEL_NAME':d['base_model'],'VLLM_PORT':'8010','EXPERIMENT_MANIFEST_PATH':str(manifest),'KAGGLE_SANDBOX_DIR':str(R/'gemma-4-developer-agent/sandbox')};log=(O/f'run_{policy}_c{c}.log').open('w');p=subprocess.Popen([str(R/'.venv/bin/python'),str(O/'run_external.py'),*d['task_ids']],env=env,stdout=log,stderr=subprocess.STDOUT);procs.append(p)
print('six matched workers started',flush=True)
for p in procs:
 code=p.wait();print('worker',p.pid,'exit',code,flush=True)
assert all(p.returncode==0 for p in procs)
