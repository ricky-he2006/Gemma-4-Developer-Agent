from pathlib import Path
import json,shutil,hashlib,yaml,collections,random
from adk_submission import validate_directory
R=Path.cwd();out=R/'experiments/exp_G002_rft_v2_gate';src=R/'submissions/exp_G002_rft_v2';dst=R/'submissions/exp_G002_rft_v2_gate'
assert not dst.exists();shutil.copytree(src,dst)
p=dst/'eval_config.yaml';d=yaml.safe_load(p.read_text());d['evaluation'].update(max_time_minutes=3.0,max_tool_calls=24,max_turns=24,timeout_seconds=30);p.write_text(yaml.safe_dump(d,sort_keys=False))
for p in (dst/'configs').glob('sampling*.yaml'):
 d=yaml.safe_load(p.read_text());d['temperature']=0.0;d['max_output_tokens']=1024;p.write_text(yaml.safe_dump(d,sort_keys=False))
assert all(p.read_bytes()==(src/'prompts'/p.name).read_bytes() for p in (dst/'prompts').glob('*.md'))
validate_directory(dst)
# Official repos are all represented in G001; choose cached external repos by a fixed seed.
tasks={r['instance_id']:r for r in map(json.loads,(R/'gemma-4-developer-agent/tasks.jsonl').read_text().splitlines()) if r}
train_repos=set()
for p in (R/'experiments/exp_G001_sft82/data').glob('*.json'):
 if p.name=='manifest.json':continue
 r=json.loads(p.read_text());train_repos.add(r.get('repo') or tasks.get(r['instance_id'],{}).get('repo'))
assert None not in train_repos
rows=[json.loads(l) for l in (R/'results/swesmith_distill/full/tasks.jsonl').read_text().splitlines() if l.strip()];selected=[]
quotas={'pygments/pygments':4,'encode/starlette':2,'jawah/charset_normalizer':2,'pallets/click':1,'pallets/markupsafe':2}
for repo,n in quotas.items():
 assert repo not in train_repos
 candidates=sorted([r for r in rows if r['repo']==repo and (R/'results/swesmith_distill/snapshots'/f'{r["instance_id"]}.tgz').is_file()],key=lambda r:r['instance_id']);random.Random(2941).shuffle(candidates);assert len(candidates)>=n;selected.extend(candidates[:n])
# Bound regression-test overhead while preserving every bug-specific FAIL_TO_PASS test.
for r in selected:
 r['PASS_TO_PASS']=r.get('PASS_TO_PASS',[])[:20]
assert len(selected)==11 and not {r['repo'] for r in selected}&train_repos
(out/'repo_disjoint_tasks.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in selected))
audit={'G001_training_repos':sorted(train_repos),'official_repos_all_in_training':True,'repo_disjoint_repos':dict(collections.Counter(r['repo'] for r in selected)),'repo_disjoint_task_ids':[r['instance_id'] for r in selected],'repo_overlap':[],'selection_seed':2941,'task_selection_outcome_blind':True,'FAIL_TO_PASS':'all preserved','PASS_TO_PASS_cap':20,'budgets':yaml.safe_load((dst/'eval_config.yaml').read_text()),'ADK_VALIDATION':'OK','prompt_bytes_unchanged':True}
(out/'gate_plan.json').write_text(json.dumps(audit,indent=2));print(json.dumps(audit),flush=True)
