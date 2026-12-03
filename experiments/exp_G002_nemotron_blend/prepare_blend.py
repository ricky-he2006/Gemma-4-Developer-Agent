from pathlib import Path
import json,glob,hashlib,sys,collections,random
R=Path.cwd();out=R/'experiments/exp_G002_nemotron_blend';sys.path.insert(0,str(R/'gemma4-swe/scripts'))
from sanitize_sft_tool_schema import process_record,SCHEMA
SCHEMA.update({'load_skill':({'skill_name':str},{}),'list_skills':({},{}),'load_skill_resource':({'skill_name':str,'file_path':str},{}),'run_skill_script':({'skill_name':str,'file_path':str},{'args':(list,dict),'short_options':dict,'positional_args':list})})
def sha(p):
 with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
audit=json.loads((out/'split_audit.json').read_text());val=set(audit['val32']);dev=set(audit['dev91']);assert not dev&val
stats=[];kept=[];allrows=[]
for bundle in sorted(out.glob('teacher_c[0-2]')):
 manifest=json.loads((bundle/'manifest.pre_run.json').read_text())
 for line in (bundle/'results/task_results.jsonl').read_text().splitlines():
  if not line.strip():continue
  row=json.loads(line);allrows.append(row);tid=row['instance_id'];assert tid in dev and tid not in val
  path=bundle/'results/traces'/f'trace_{tid}.json';trace=json.loads(path.read_text());messages=[{'role':'system','content':(R/'submissions/exp_G001_verify_fix/prompts/baseline_solver.md').read_text()}];tools=0;fee=0;malformed=0
  for step in trace['steps']:
   if step.get('source')=='user':messages.append({'role':'user','content':step.get('message','')})
   calls=step.get('tool_calls',[])
   if calls:
    tools+=len(calls);obs=step.get('observation',{}).get('content');malformed+=int(len(calls)!=1 or obs is None)
    tcs=[]
    for c in calls:
     tcs.append({'id':c.get('tool_call_id'),'type':'function','function':{'name':c.get('function_name'),'arguments':c.get('arguments')}})
    messages.append({'role':'assistant','content':step.get('message',''),'tool_calls':tcs})
    if len(calls)==1 and obs is not None:
     messages.append({'role':'tool','name':calls[0].get('function_name'),'tool_call_id':calls[0].get('tool_call_id'),'content':obs if isinstance(obs,str) else json.dumps(obs)})
     text=str(obs);fee+=int('FileEditError' in text or 'old_string not found' in text);malformed+=int('INVALID_ARGUMENTS' in text or 'MalformedToolCall' in text)
   elif step.get('source')=='agent' and step.get('message'):messages.append({'role':'assistant','content':step['message'],'loss':False})
  record={'instance_id':tid,'task_id':tid,'split':'train','source':'nemotron_ultra_dev91_verified','messages':messages,'provenance':{'attempt_id':row['attempt_id'],'evaluator_resolved':bool(row.get('resolved')),'trajectory_path':str(path.relative_to(R)),'trajectory_sha256':sha(path),'evaluated_patch_sha256':row.get('evaluated_patch_sha256'),'teacher_model':manifest['cloud_model_id'],'cloud_checkpoint_hash':None,'gold_exposed':False,'task_split':'dev91'}}
  try:_,issues,_=process_record(record,normalize=False);malformed+=len(issues)
  except Exception:malformed+=1
  accepted=bool(row.get('resolved')) and malformed==0 and fee<=1 and tools<=28
  stats.append({'task_id':tid,'resolved':bool(row.get('resolved')),'malformed_tool_calls':malformed,'FileEditError':fee,'total_tools':tools,'accepted':accepted})
  if accepted:kept.append(record)
assert len(allrows)==91 and len({r['instance_id'] for r in allrows})==91,'Incomplete dev91 harvest'
(out/'filter_audit.json').write_text(json.dumps(stats,indent=2));(out/'clean_teacher.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in kept))
if not kept:raise SystemExit('NO_ELIGIBLE_TEACHER_WINS: refusing empty-teacher blend')
base=[]
for p in sorted((R/'experiments/exp_G001_sft82/data').glob('*.json')):
 if p.name=='manifest.json':continue
 r=json.loads(p.read_text());assert r.get('task_id',r.get('instance_id')) not in val;_,issues,_=process_record(r,normalize=False);assert not issues,(p,issues);r['blend_provenance']={'source_path':str(p.relative_to(R)),'source_sha256':sha(p),'source_group':'G001_82'};base.append(r)
assert len(base)==82
rng=random.Random(1337);teacher=[]
# Equal group weight by deterministic repeat sampling, preserving every original G001 trace.
while len(teacher)<82:
 batch=list(kept);rng.shuffle(batch);teacher.extend(batch)
rows=[('g001',r) for r in base]+[('teacher',r) for r in teacher[:82]];rng.shuffle(rows)
data=out/'data';data.mkdir();files=[]
for i,(group,r) in enumerate(rows):
 p=data/f'{i:04d}_{group}_{r["instance_id"]}.json';p.write_text(json.dumps(r));files.append({'path':str(p.relative_to(R)),'sha256':sha(p),'group':group})
manifest={'provenance_complete':True,'count':164,'G001_count':82,'teacher_sampling_count':82,'teacher_unique_wins':len(kept),'val32_overlap':0,'sampling':'equal-weight deterministic teacher resampling seed1337','filter':{'resolved':True,'malformed_tool_calls':0,'FileEditError_max':1,'total_tools_max':28},'rows':files}
(data/'manifest.json').write_text(json.dumps(manifest,indent=2));print(json.dumps({k:v for k,v in manifest.items() if k!='rows'}),flush=True)
