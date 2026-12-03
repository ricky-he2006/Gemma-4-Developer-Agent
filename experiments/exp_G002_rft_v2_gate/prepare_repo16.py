from pathlib import Path
import json,random,shutil,yaml,hashlib
from adk_submission import validate_directory
R=Path.cwd();out=R/'experiments/exp_G002_rft_v2_gate';plan=json.loads((out/'gate_plan.json').read_text());train=set(x.lower() for x in plan['G001_training_repos']+plan['RFT_training_repos']);rows=[json.loads(l) for l in (R/'results/swesmith_distill/full/tasks.jsonl').read_text().splitlines() if l.strip()]
quotas={'pygments/pygments':10,'encode/starlette':2,'jawah/charset_normalizer':1,'pallets/click':1,'pallets/markupsafe':2};selected=[]
for repo,n in quotas.items():
 assert repo.lower() not in train
 candidates=sorted([r for r in rows if r['repo']==repo and r.get('problem_statement','').strip() and 0<len(r.get('FAIL_TO_PASS',[]))<=200 and len(r['test_files'])<=3 and (R/'results/swesmith_distill/snapshots'/f'{r["instance_id"]}.tgz').is_file()],key=lambda r:r['instance_id']);random.Random(2941).shuffle(candidates);assert len(candidates)>=n;selected.extend(candidates[:n])
for r in selected:
 r['problem_statement']=r['problem_statement'].split('<teacher_hint>')[0].rstrip();assert r['problem_statement'] and r.get('patch')
 # Require all bug tests and regression nodes within the selected test files.
 targets=set(r['test_files']);r['PASS_TO_PASS']=[n for n in r.get('PASS_TO_PASS',[]) if n.split('::')[0] in targets][:20]
assert len(selected)==16
(out/'repo_disjoint_tasks.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in selected))
tools=['run_command','read_file','edit_file','write_file','get_status','submit_patch']
class Loader(yaml.SafeLoader):pass
Loader.add_constructor('!include',lambda loader,node:loader.construct_scalar(node))
for policy,adapter in [('rft','exp_G002_rft_v2'),('onpolicy','e4b_onpolicy_v2')]:
 dst=R/'submissions'/f'exp_repo16_{policy}';assert not dst.exists();shutil.copytree(R/'submissions/exp_G002_rft_v2_gate',dst,ignore=shutil.ignore_patterns('adapters'))
 ad=dst/'adapters'/adapter;ad.mkdir(parents=True)
 for f in ['adapter_config.json','adapter_model.safetensors']:shutil.copy2(R/'adapters'/adapter/f,ad/f)
 for p in (dst/'sub_agents').glob('*.yaml'):
  text=p.read_text().replace('adapter: exp_G002_rft_v2','adapter: '+adapter);lines=text.splitlines();start=lines.index('tools:');end=start+1
  while end<len(lines) and lines[end].startswith('  - '):end+=1
  lines[start:end]=['tools:']+['  - '+name for name in tools];p.write_text('\n'.join(lines)+'\n');d=yaml.load(p.read_text(),Loader=Loader);assert d['tools']==tools and d['model']=='gemma-4-e4b-it-qat-w4a16-ct'
 validate_directory(dst)
 # A dedicated serving-only bundle lets ADK discover both adapters exactly as directories.
 serving=out/'serving_bundle/adapters'/adapter;serving.mkdir(parents=True,exist_ok=True)
 for f in ['adapter_config.json','adapter_model.safetensors']:shutil.copy2(ad/f,serving/f)
plan.update(repo_disjoint_task_ids=[r['instance_id'] for r in selected],repo_disjoint_repos=quotas,repo_disjoint_n=16,corpus='SWE-smith-py cached snapshots (NOT SWE-bench Verified/Lite)',PASS_TO_PASS='up to20 nodes in selected test files; all FAIL_TO_PASS preserved',tools=tools,teacher_solution_hints_removed=True,Right_File='overlap with public gold repair patch files; gold never passed to model')
(out/'gate_plan.json').write_text(json.dumps(plan,indent=2));print('REPO16_PREPARED 16 tasks / 5 unseen repos; BOTH_ADK_VALIDATION=OK; SIX_TOOLS_IDENTICAL=YES')
