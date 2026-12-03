from pathlib import Path
import json,hashlib,glob,re,sys,collections
R=Path.cwd();out=R/'experiments/exp_G002_rft_v2';sys.path.insert(0,str(R/'gemma4-swe/scripts'))
from sanitize_sft_tool_schema import process_record

def sha(p):
 with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
audit=json.loads((out/'split_audit.json').read_text());dev=set(audit['dev91']);held=set(audit['val32']+audit['val38']+audit['clean_heldout']);assert len(dev)==91 and not dev&held
system=(R/'submissions/exp_G001_sft82/prompts/baseline_solver.md').read_text();revpath=R/'gemma4-swe/data/improvement_program_v1/training_patch_revocations.json';rev={r['patch_sha256'] for r in json.loads(revpath.read_text())['patches']} if revpath.exists() else set()
counts=collections.Counter();stats=[];eligible=[];seen_attempts=set()
for d in sorted(glob.glob('results/improvement_program_v1/candidate_exp_G001_pass8_k*_c*')):
 p=Path(d);manifest=json.loads((p/'manifest.pre_run.json').read_text());label=manifest['candidate_label'];rollout=int(re.search(r'_k(\d+)_',label)[1])
 for line in (p/'results/task_results.jsonl').read_text().splitlines():
  if not line.strip():continue
  row=json.loads(line);tid=row['instance_id'];assert tid in dev and tid not in held;key=(tid,rollout);assert key not in seen_attempts;seen_attempts.add(key);counts[tid]+=1
  if not row.get('resolved'):
   stats.append({'task_id':tid,'rollout':rollout,'resolved':False,'accepted':False,'rejection_reason':'not_resolved','attempt_id':row['attempt_id']});continue
  path=p/'results/traces'/f'trace_{tid}.json'
  if not path.is_file():
   stats.append({'task_id':tid,'rollout':rollout,'resolved':True,'accepted':False,'rejection_reason':'missing_trajectory','attempt_id':row['attempt_id']});continue
  trace=json.loads(path.read_text());messages=[{'role':'system','content':system}];tools=fee=malformed=0;submit=False
  for step in trace['steps']:
   if step.get('source')=='user':messages.append({'role':'user','content':step.get('message','')})
   calls=step.get('tool_calls',[])
   if calls:
    tools+=len(calls);malformed+=sum(c.get('function_name') not in {'run_command','read_file','edit_file','submit_patch'} for c in calls);obs=step.get('observation',{}).get('content');malformed+=int(len(calls)!=1 or obs is None)
    tcs=[{'id':c.get('tool_call_id'),'type':'function','function':{'name':c.get('function_name'),'arguments':c.get('arguments')}} for c in calls];submit|=any(c['function']['name']=='submit_patch' for c in tcs)
    messages.append({'role':'assistant','content':step.get('message',''),'tool_calls':tcs})
    if len(calls)==1 and obs is not None:
     content=obs if isinstance(obs,str) else json.dumps(obs);messages.append({'role':'tool','name':calls[0].get('function_name'),'tool_call_id':calls[0].get('tool_call_id'),'content':content});fee+=int('FileEditError' in content or 'old_string not found' in content);malformed+=int('INVALID_ARGUMENTS' in content or 'MalformedToolCall' in content)
   elif step.get('source')=='agent' and step.get('message'):messages.append({'role':'assistant','content':step['message']})
  record={'instance_id':tid,'task_id':tid,'split':'train','source':'G001_pass8_onpolicy','messages':messages,'final_patch_sha256':row['evaluated_patch_sha256'],'provenance':{'attempt_id':row['attempt_id'],'rollout':rollout,'trajectory_path':str(path),'trajectory_sha256':sha(path),'task_results_path':str(p/'results/task_results.jsonl'),'evaluated_patch_path':str(p/'results/patches'/f'{tid}.patch'),'evaluated_patch_sha256':row['evaluated_patch_sha256'],'resolved':row['resolved'],'submit_patch_present':submit,'G001_prompt_sha256':hashlib.sha256(system.encode()).hexdigest(),'model_adapter_sha256':manifest['adapter_sha256'],'gold_exposed':False}}
  try:_,issues,_=process_record(record,normalize=False);malformed+=len(issues)
  except Exception:malformed+=1
  log=p/'results/logs'/f'{tid}.log';evidence=json.dumps(trace)+(log.read_text(errors='replace') if log.exists() else '')
  if malformed==0 and re.search(r'INVALID_ARGUMENTS|MalformedToolCall|[Ff]ailed to parse tool.?call',evidence):malformed=1
  accepted=bool(row.get('resolved')) and malformed==0 and fee<=1 and row['evaluated_patch_sha256'] not in rev
  metric={'task_id':tid,'rollout':rollout,'resolved':bool(row.get('resolved')),'malformed_tool_calls':malformed,'FileEditError':fee,'total_tools':tools,'patch_sha256':row['evaluated_patch_sha256'],'revoked':row['evaluated_patch_sha256'] in rev,'accepted':accepted,'submit_patch_present':submit,'attempt_id':row['attempt_id']};stats.append(metric)
  if accepted:eligible.append((metric,record))
assert len(stats)==728 and set(counts)==dev and all(c==8 for c in counts.values()),f'Incomplete Pass@8: {len(stats)}/728'
(out/'rollout_filter_audit.json').write_text(json.dumps(stats,indent=2));selected=[]
for tid in sorted(dev):
 candidates=sorted((x for x in eligible if x[0]['task_id']==tid),key=lambda x:(x[0]['FileEditError'],x[0]['total_tools'],len(json.dumps(x[1]['messages'])),x[0]['attempt_id']));patches=set()
 for metric,record in candidates:
  if metric['patch_sha256'] in patches:continue
  selected.append(record);patches.add(metric['patch_sha256'])
  if len(patches)==2:break
(out/'selected_wins.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in selected))
if not selected:raise SystemExit('NO_ELIGIBLE_PASS8_WINS: refusing training')
recovery_rows=json.loads((out/'source_patch_recovery/audit.json').read_text())+json.loads((out/'source_patch_legacy/audit.json').read_text());recovered={r['source_path']:r for r in recovery_rows};assert len(recovered)==82 and all(r['size_matches'] or r.get('artifact_hash_matches') for r in recovered.values())
base=[];retention_revoked=[]
for p in sorted((R/'experiments/exp_G001_sft82/data').glob('*.json')):
 if p.name=='manifest.json':continue
 r=json.loads(p.read_text());recovery=recovered.get(str(p.relative_to(R)))
 assert recovery and sha(R/recovery['patch_path'])==recovery['patch_sha256']
 if r.get('final_patch_sha256'):r['historical_patch_sha256']=r['final_patch_sha256']
 r['final_patch_sha256']=recovery['patch_sha256'];r['patch_hash_recovery']=recovery
 assert r['instance_id'] not in held
 if r['final_patch_sha256'] in rev or r.get('historical_patch_sha256') in rev:
  retention_revoked.append({'source_path':str(p.relative_to(R)),'task_id':r['instance_id'],'patch_sha256':r['final_patch_sha256']});continue
 _,issues,_=process_record(r,normalize=False);assert not issues
 r['source_provenance']={'source_path':str(p.relative_to(R)),'source_sha256':sha(p),'source_group':'G00182'}
 # Use the exact untouched inference prompt in copied training examples.
 for m in r['messages']:
  if m.get('role')=='system':m['content']=system
 base.append(r)
assert len(base)+len(retention_revoked)==82
# Super teacher (G001-compatible sanitized). 1x weight, plus 1 extra copy iff Pass@8 solved 0/8.
super_path=R/'experiments/exp_SB_super_harvest/clean_teacher_g001compat.jsonl'
assert super_path.is_file(),'missing sanitized Super teacher jsonl'
super_rows=[]
for line in super_path.read_text().splitlines():
 if not line.strip():continue
 r=json.loads(line);tid=r['instance_id'];h=r['final_patch_sha256']
 assert tid in dev and tid not in held and h not in rev
 for m in r['messages']:
  if m.get('role')=='system':m['content']=system
 _,issues,_=process_record(r,normalize=False);assert not issues,(tid,issues)
 assert not any(k in m for m in r['messages'] for k in ('reasoning_content','reasoning','thinking') if m.get(k))
 r['source_provenance']={'source_path':str(super_path.relative_to(R)),'source_group':'Super','teacher_model':'nvidia/nemotron-3.5-super-vl-120b-a12b'}
 super_rows.append(r)
pass8_solve_counts=collections.Counter(s['task_id'] for s in stats if s.get('resolved'))
records=[];hashes=set();dupes=0
for group,rs in [('G00182',base),('Pass8',selected),('Super',super_rows)]:
 for r in rs:
  h=r['final_patch_sha256']
  if h in hashes:dupes+=1;continue
  hashes.add(h);records.append((group,r))
# Intentional Super upsample for tasks with 0/8 Pass@8 solves (same patch hash, distinct row).
super_upsample=[]
for r in super_rows:
 tid=r['instance_id']
 if pass8_solve_counts.get(tid,0)==0 and any(g=='Super' and x['instance_id']==tid for g,x in records):
  up=json.loads(json.dumps(r));up['source_provenance']=dict(up.get('source_provenance') or {});up['source_provenance']['upsample']='pass8_zero_solve_extra_copy'
  super_upsample.append(up);records.append(('SuperUpsample',up))
data=out/'data'
if data.exists():
 for p in data.glob('*'):
  if p.is_file():p.unlink()
else:
 data.mkdir()
files=[];train_lines=[]
for i,(group,r) in enumerate(records):
 p=data/f'{i:04d}_{group}_{r["instance_id"]}.json';p.write_text(json.dumps(r));files.append({'path':str(p.relative_to(R)),'sha256':sha(p),'source_group':group,'instance_id':r['instance_id'],'final_patch_sha256':r['final_patch_sha256'],'upsample':bool((r.get('source_provenance') or {}).get('upsample'))});train_lines.append(json.dumps(r))
(out/'train.jsonl').write_text(''.join(x+'\n' for x in train_lines))
summary={'provenance_complete':True,'K':8,'attempts':728,'pass_at_8_tasks':len({s['task_id'] for s in stats if s['resolved']}),'passing_rollouts':sum(s['resolved'] for s in stats),'eligible_rollouts':len(eligible),'selection_order':['FileEditError','total_tools','message_bytes','attempt_id'],'selected_new_traces':len(selected),'selected_new_unique_tasks':len({r['instance_id'] for r in selected}),'source_G001_traces':82,'super_teacher_input':len(super_rows),'super_teacher_after_dedup':sum(g=='Super' for g,_ in records),'super_upsample_zero_pass8':len(super_upsample),'super_upsample_task_ids':[r['instance_id'] for r in super_upsample],'retention_revoked_dropped':len(retention_revoked),'retention_revoked_records':retention_revoked,'retention_usable_before_dedup':len(base),'retention_patch_hash_method':'replayed raw git diff bytes; historical identifiers preserved separately','exact_patch_duplicates_removed':dupes,'retention_traces_after_dedup':sum(g=='G00182' for g,r in records),'new_traces_after_dedup':sum(g=='Pass8' for g,r in records),'total_training_traces':len(records),'unique_training_tasks':len({r['instance_id'] for _,r in records}),'unique_patch_hashes':len({r['final_patch_sha256'] for _,r in records}),'heldout_overlap':0,'system_prompt_sha256':hashlib.sha256(system.encode()).hexdigest(),'train_jsonl':'experiments/exp_G002_rft_v2/train.jsonl','blend':'G00182 + Pass8(max2 shortest/task) + Super(1x) + SuperUpsample(Pass8 0/8 only)','rows':files}
(data/'manifest.json').write_text(json.dumps(summary,indent=2));print(json.dumps({k:v for k,v in summary.items() if k!='rows'},indent=2),flush=True)
