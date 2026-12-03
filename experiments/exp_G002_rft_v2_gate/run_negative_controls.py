from pathlib import Path
import asyncio,json,time,dataclasses
from swegemma.config import EvalConfig
from adk_submission import ModelRegistry
from swegemma.evaluate import Evaluator
from swegemma.models.task import Task
from swegemma.harness.verification import verify_task
R=Path.cwd();O=R/'experiments/exp_G002_rft_v2_gate'
class ExternalTask(Task):
 def __init__(self,row):
  object.__setattr__(self,'_target_files',row['test_files']);super().__init__(**{k:v for k,v in row.items() if k in {f.name for f in dataclasses.fields(Task)}})
 @property
 def test_files(self):return self._target_files
async def main():
 sem=asyncio.Semaphore(4);results=[];rows=[json.loads(l) for l in (O/'repo_disjoint_tasks.jsonl').read_text().splitlines() if l.strip()]
 async def one(row):
  async with sem:
   task=ExternalTask(row);out=O/'negative_controls'/task.instance_id;out.mkdir(parents=True,exist_ok=True)
   cfg=EvalConfig(models=ModelRegistry(),tasks_path=O/'repo_disjoint_tasks.jsonl',snapshots_dir=R/'results/swesmith_distill/snapshots',results_dir=out,submission_dir=R/'submissions/exp_repo16_rft',image='gemma4-sandbox:local',sandbox='docker',timeout_seconds=30,verification_timeout_seconds=30,wheels_dir=R/'gemma-4-developer-agent/wheels')
   evaluator=Evaluator(cfg);start=time.perf_counter()
   try:
    r=await verify_task(evaluator.docker,cfg,task,cfg.snapshots_dir/f'{task.instance_id}.tgz',agent_patch="",start_time=start)
    d={'task_id':task.instance_id,'repo':task.repo,'buggy_snapshot_resolved':r.resolved,'exit':r.test_exit_code,'error':r.error,'seconds':round(time.perf_counter()-start,2)};(out/'output.txt').write_text(r.test_output or '')
   except Exception as e:d={'task_id':task.instance_id,'repo':task.repo,'buggy_snapshot_resolved':False,'error':type(e).__name__+': '+str(e)[:220],'seconds':round(time.perf_counter()-start,2)}
   results.append(d);print(json.dumps(d),flush=True)
 await asyncio.gather(*(one(r) for r in rows));(O/'negative_control_results.json').write_text(json.dumps(results,indent=2))
asyncio.run(main())
