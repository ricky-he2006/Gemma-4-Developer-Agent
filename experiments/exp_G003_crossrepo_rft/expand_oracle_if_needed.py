#!/usr/bin/env python3
"""If harvest_plan has <40 tasks, oracle more pygments candidates until >=40 or exhausted."""
from __future__ import annotations
import asyncio, collections, dataclasses, json, os, random, re, time
from pathlib import Path
from adk_submission import ModelRegistry
from swegemma.config import EvalConfig
from swegemma.evaluate import Evaluator
from swegemma.harness.verification import verify_task
from swegemma.models.task import Task

R=Path.cwd(); OUT=R/'experiments/exp_G003_crossrepo_rft'; GATE=R/'experiments/exp_G002_rft_v2_gate'
SNAP=R/'results/swesmith_distill/snapshots'; TARGET=48
os.environ['KAGGLE_SANDBOX_DIR']=str(R/'gemma-4-developer-agent/sandbox')

class ExternalTask(Task):
 def __init__(self,row):
  object.__setattr__(self,'_target_files',row['test_files']); super().__init__(**{k:v for k,v in row.items() if k in {f.name for f in dataclasses.fields(Task)}})
 @property
 def test_files(self): return self._target_files

def reverse_bug_patch(patch:str)->str:
 lines=patch.splitlines(True); out=[]; i=0
 while i<len(lines):
  s=lines[i]
  if s.startswith('--- '):
   a=s.replace('--- a/','+++ b/',1); b=lines[i+1].replace('+++ b/','--- a/',1); out.extend([b,a]); i+=2; continue
  if s.startswith('@@ '): s=re.sub(r'^@@ -([^ ]+) \+([^ ]+) @@', r'@@ -\2 +\1 @@', s)
  elif s.startswith('+'): s='-'+s[1:]
  elif s.startswith('-'): s='+'+s[1:]
  elif s.startswith('index '): s=re.sub(r'index ([^.]+)\.\.([^ ]+)', r'index \2..\1', s)
  out.append(s); i+=1
 return ''.join(out)

def prepare(r):
 r=dict(r); r['problem_statement']=r.get('problem_statement','').split('<teacher_hint>')[0].rstrip()
 r['patch']=reverse_bug_patch(r['patch']); r['gold_patch_direction']='reverse of source bug-injection patch'
 r['test_files']=sorted({x.split('::')[0] for x in r.get('FAIL_TO_PASS',[])}) or r.get('test_files',[])
 targets=set(r['test_files']); r['PASS_TO_PASS']=[x for x in r.get('PASS_TO_PASS',[]) if x.split('::')[0] in targets][:20]
 return r

async def oracle(rows):
 sem=asyncio.Semaphore(4); results=[]; tasks_path=OUT/'oracle_candidates_wave2.jsonl'
 tasks_path.write_text(''.join(json.dumps(r)+'\n' for r in rows))
 sub=R/'submissions/exp_repo16_rft'
 async def one(row):
  async with sem:
   task=ExternalTask(row); out=OUT/'environment_checks'/task.instance_id; out.mkdir(parents=True, exist_ok=True)
   cfg=EvalConfig(models=ModelRegistry(),tasks_path=tasks_path,snapshots_dir=SNAP,results_dir=out,submission_dir=sub,image='gemma4-sandbox:local',sandbox='docker',timeout_seconds=30,verification_timeout_seconds=30,wheels_dir=R/'gemma-4-developer-agent/wheels')
   evaluator=Evaluator(cfg); start=time.perf_counter()
   try:
    r=await verify_task(evaluator.docker,cfg,task,SNAP/f'{task.instance_id}.tgz',agent_patch=task.patch,start_time=start)
    d={'task_id':task.instance_id,'repo':task.repo,'gold_patch_passed':r.resolved,'exit':r.test_exit_code,'error':r.error,'seconds':round(time.perf_counter()-start,2)}
   except Exception as e:
    d={'task_id':task.instance_id,'repo':task.repo,'gold_patch_passed':False,'error':type(e).__name__+': '+str(e)[:220],'seconds':round(time.perf_counter()-start,2)}
   results.append(d); print(json.dumps(d), flush=True)
 await asyncio.gather(*(one(r) for r in rows)); return results

def main():
 plan_path=OUT/'harvest_plan.json'
 while not plan_path.exists():
  print('WAIT_WAVE1', flush=True); time.sleep(20)
 plan=json.loads(plan_path.read_text())
 if plan['n']>=40:
  print('ALREADY_ENOUGH', plan['n']); return
 selected_ids=set(plan['task_ids'])
 # merge prior passed checks
 checks=[]
 for p in [OUT/'environment_check_results.json', GATE/'all_oracle_results.json']:
  if p.exists(): checks+=json.loads(p.read_text())
 # load current harvest rows
 by={json.loads(l)['instance_id']:json.loads(l) for l in (OUT/'harvest_tasks.jsonl').read_text().splitlines() if l.strip()}
 selected=[by[i] for i in plan['task_ids'] if i in by]
 ext16=set(json.loads((GATE/'gate_plan.json').read_text())['repo_disjoint_task_ids'])
 held=set(json.loads((OUT/'split_audit.json').read_text())['val32']+json.loads((OUT/'split_audit.json').read_text())['val38']+json.loads((OUT/'split_audit.json').read_text())['clean_heldout'])
 already=selected_ids|{x['task_id'] for x in checks}
 rows=[json.loads(l) for l in (R/'results/swesmith_distill/full/tasks.jsonl').read_text().splitlines() if l.strip()]
 cands=[]
 for r in rows:
  if r['repo']!='pygments/pygments': continue
  tid=r['instance_id']
  if tid in ext16 or tid in held or tid in already: continue
  if not (SNAP/f'{tid}.tgz').is_file(): continue
  if not (0<len(r.get('FAIL_TO_PASS',[]))<=200): continue
  cands.append(prepare(r))
 random.Random(20261130).shuffle(cands)
 wave=cands[:120]
 print('WAVE2', len(wave), 'have', len(selected), flush=True)
 (OUT/'oracle_candidates_wave2.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in wave))
 res=asyncio.run(oracle(wave))
 checks+=res
 (OUT/'environment_check_results_wave2.json').write_text(json.dumps(res, indent=2))
 by_new={r['instance_id']:r for r in wave}
 for x in res:
  if x.get('gold_patch_passed') and x['task_id'] in by_new and x['task_id'] not in selected_ids:
   selected.append(by_new[x['task_id']]); selected_ids.add(x['task_id'])
  if len(selected)>=TARGET: break
 assert len(selected)>=40, f'only {len(selected)} after wave2'
 selected=selected[:TARGET]
 (OUT/'harvest_tasks.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in selected))
 plan={'n':len(selected),'repos':dict(collections.Counter(r['repo'] for r in selected)),'task_ids':[r['instance_id'] for r in selected],'ext16_overlap':0,'heldout_overlap':0,'Pass_K':6,'temperature':0.75,'sampler_adapter':'exp_G001_e4b_sft82','wave':'1+2'}
 (OUT/'harvest_plan.json').write_text(json.dumps(plan, indent=2))
 print('HARVEST_FINAL', json.dumps(plan, indent=2), flush=True)

if __name__=='__main__':
 main()
