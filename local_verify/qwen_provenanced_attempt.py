"""Single-task Qwen teacher runner with exact task/patch/evaluator provenance."""
from __future__ import annotations
import asyncio, hashlib, json, os, sys
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]
PKG=ROOT/'gemma-4-developer-agent'
AGENT=Path(os.environ.get('SUBMISSION_DIR',ROOT/'submissions/qwen_teacher')).resolve()
RESULTS=Path(os.environ['RESULTS_DIR']).resolve()
MODEL_NAME=os.environ.get('TEACHER_MODEL','spark')
PORT=int(os.environ.get('VLLM_PORT','8000'))
MANIFEST=Path(os.environ['EXPERIMENT_MANIFEST_PATH']).resolve()

def sha_bytes(data:bytes)->str: return hashlib.sha256(data).hexdigest()
def sha_file(path:Path)->str:
 h=hashlib.sha256()
 with path.open('rb') as f:
  for b in iter(lambda:f.read(4*1024*1024),b''): h.update(b)
 return h.hexdigest()

def main():
 if not MANIFEST.is_file(): raise SystemExit('missing pre-run manifest')
 manifest=json.loads(MANIFEST.read_text())
 requested=[x for x in sys.argv[1:] if not x.startswith('-')]
 if len(requested)!=1 or requested[0] not in manifest.get('task_ids',[]): raise SystemExit('run exactly one manifest-covered task')
 if RESULTS.exists() and any(RESULTS.iterdir()): raise SystemExit(f'refusing nonempty result dir: {RESULTS}')
 os.environ.setdefault('LITELLM_LOCAL_MODEL_COST_MAP','True')
 os.environ.setdefault('LITELLM_TELEMETRY','False')
 os.environ.setdefault('OTEL_SDK_DISABLED','true')
 import litellm
 from adk_submission import VllmConfig, VllmServer, discover_adapters
 from adk_submission.discovery import discover_declared_models
 from google.adk.agents.context_cache_config import ContextCacheConfig
 from google.adk.apps._configs import EventsCompactionConfig
 from swegemma.config import EvalConfig, build_submission_limits
 from swegemma.evaluate import Evaluator
 from swegemma.models.task import load_tasks
 litellm.drop_params=True
 declared=discover_declared_models(AGENT)
 if declared!={MODEL_NAME}: raise SystemExit(f'wrong declared teacher model: {declared}')
 adapters=discover_adapters(AGENT)
 server=VllmServer(VllmConfig(model=MODEL_NAME,host='127.0.0.1',port=PORT),adapter_manifest=adapters)
 models=server.create_model_registry(aliases=[MODEL_NAME],model_prefix='openai/',api_key='EMPTY')
 # YAML is parsed through a manifest-pinned, isolated config copy.
 import yaml
 cfg_path=Path(os.environ.get('EVAL_CONFIG_PATH',AGENT/'eval_config.yaml')).resolve()
 if str(cfg_path) != manifest['evaluation_config_path']:
  raise SystemExit('evaluation config path does not match pre-run manifest')
 if sha_file(cfg_path) != manifest['evaluation_config_sha256']:
  raise SystemExit('evaluation config changed after pre-run manifest')
 cfg=yaml.safe_load(cfg_path.read_text(encoding='utf-8'))
 section=cfg.get('evaluation',cfg)
 limits,gen_constraints=build_submission_limits()
 tasks=load_tasks(PKG/'tasks.jsonl')
 tasks=[t for t in tasks if t.instance_id==requested[0]]
 if len(tasks)!=1: raise SystemExit('task missing from canonical inventory')
 RESULTS.mkdir(parents=True,exist_ok=True)
 config=EvalConfig(tasks_path=PKG/'tasks.jsonl',snapshots_dir=PKG/'snapshots',results_dir=RESULTS,
   submission_dir=AGENT,models=models,image='gemma4-sandbox:local',sandbox='docker',
   timeout_seconds=int(section.get('timeout_seconds',120)),max_time_minutes=float(section.get('max_time_minutes',9)),
   max_tool_calls=int(section.get('max_tool_calls',80)),max_turns=int(section.get('max_turns',120)),
   limits=limits,generation_constraints=gen_constraints,adapter_manifest=adapters,
   context_cache_config=ContextCacheConfig(min_tokens=2048,ttl_seconds=1800,cache_intervals=10),
   events_compaction_config=EventsCompactionConfig(compaction_interval=15,overlap_size=2,token_threshold=14336,event_retention_size=5),
   graph_dir=str(PKG/'graphs'),embeddings_dir=str(PKG/'embeddings'),wheels_dir=PKG/'wheels',verbose=False,display_mode='quiet')
 evaluator=Evaluator(config)
 task=tasks[0]
 snap=manifest['task_snapshots'][task.instance_id]
 snapshot_path=Path(snap['path']).resolve()
 if not snapshot_path.is_file() or sha_file(snapshot_path) != snap['sha256']:
  raise SystemExit('task snapshot missing or changed after pre-run manifest')
 if task.base_commit != snap['base_commit'] or task.repo != snap['repo']:
  raise SystemExit('canonical task identity differs from pre-run manifest')
 async def run():
  result=await evaluator.evaluate_task(task=task,task_index=1,total_tasks=1)
  patch=(result.agent_patch or '').encode('utf-8')
  safe=task.instance_id.replace('/','__')
  patches=RESULTS/'patches';patches.mkdir(parents=True,exist_ok=True)
  patch_path=patches/f'{safe}.patch';patch_path.write_bytes(patch)
  trace_path=Path(result.trace_json_path) if result.trace_json_path else None
  if trace_path and not trace_path.is_absolute(): trace_path=RESULTS/trace_path
  if trace_path and not trace_path.is_file(): trace_path=None
  attempt_id=f"{manifest['experiment_id']}:{task.instance_id}:1"
  row={'task_id':task.instance_id,'attempt_id':attempt_id,'model_name':MODEL_NAME,
       'checkpoint_or_deployment_sha256':manifest['teacher_deployment_sha256'],
       'snapshot_path':snap['path'],'snapshot_sha256':snap['sha256'],
       'resolved':bool(result.resolved),'test_exit_code':result.test_exit_code,'error':result.error,
       'patch_path':str(patch_path.relative_to(RESULTS)),'patch_sha256':sha_bytes(patch),'patch_bytes':len(patch),
       'patch_evaluator_same_call':True,'tool_calls':result.tool_calls,
       'duration_seconds':round(float(result.duration_seconds or 0),1),
       'trajectory_path':str(trace_path.relative_to(RESULTS)) if trace_path else None,
       'trajectory_sha256':sha_file(trace_path) if trace_path else None,
       'evaluator_reference':'Swegemma evaluate_task returned this TaskResult for the exact patch in the same call',
       'selection_gold_informed':manifest['selection_gold_informed'],
       'gold_oracle_passed_to_agent':False,
       'tool_schema_validated_postrun':False}
  (RESULTS/'task_result.json').write_text(json.dumps(row,indent=2)+'\n')
  summary={'instance_id':task.instance_id,'resolved':row['resolved'],'exit_code':result.test_exit_code,
           'patch_chars':len(patch),'tool_calls':result.tool_calls,'duration_seconds':row['duration_seconds'],
           'error':(result.error or '')[:500]}
  (RESULTS/'summary.jsonl').write_text(json.dumps(summary)+'\n')
  hidden={'instance_id':task.instance_id,'resolved':row['resolved'],'test_exit_code':result.test_exit_code,
          'error':result.error,'test_output':result.test_output or '',
          'trace_json_path':row['trajectory_path'],'patch_sha256':row['patch_sha256']}
  hd=RESULTS/'hidden_eval';hd.mkdir(parents=True,exist_ok=True)
  (hd/f'{safe}.json').write_text(json.dumps(hidden,indent=2)+'\n')
  print(json.dumps({'task_id':task.instance_id,'resolved':row['resolved'],'patch_bytes':len(patch),
                    'tools':result.tool_calls,'duration_seconds':row['duration_seconds']},indent=2),flush=True)
 asyncio.run(run())
if __name__=='__main__':main()
