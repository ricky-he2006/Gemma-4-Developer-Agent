"""Conservative public tool conversion; source evidence remains immutable."""
import hashlib,json,re,shlex
from pathlib import Path
import pyarrow.parquet as pq
ROOT=Path(__file__).resolve().parents[1]
SOURCE=ROOT/'gemma4-swe/data/improvement_program_v1/external_swesmith_all_v1'
OUT=ROOT/'gemma4-swe/data/improvement_program_v1/external_swesmith_converted_v2';OUT.mkdir(exist_ok=False)
import sys
sys.path.insert(0,str(ROOT/'gemma4-swe/scripts'))
from sanitize_sft_tool_schema import process_record
counts={};accepted=[]
def count(key):counts[key]=counts.get(key,0)+1
def text(content):
 if content is None:return ''
 if isinstance(content,str):return content
 if isinstance(content,list) and all(x.get('type')=='text' for x in content):return '\n'.join(x['text'] for x in content)
 raise ValueError('nontext content')
def path(value):
 if not isinstance(value,str) or '..' in Path(value).parts:raise ValueError('unsafe path')
 return value.replace('/testbed/','/workspace/').replace('/testbed','/workspace')
def convert(call):
 function=call['function'];name=function['name'];args=function.get('arguments') or {};args=json.loads(args) if isinstance(args,str) else args
 if name=='bash' and set(args)<={'command'} and isinstance(args.get('command'),str):name='run_command';args={'command':args['command'].replace('/testbed','/workspace')}
 elif name=='submit' and not args:name='submit_patch'
 elif name=='str_replace_editor':
  command=args.get('command');filepath=path(args.get('path'))
  if command=='str_replace' and isinstance(args.get('old_str'),str) and isinstance(args.get('new_str'),str):
   name='edit_file';args={'filepath':filepath,'old_string':args['old_str'],'new_string':args['new_str']}
  elif command=='create' and isinstance(args.get('file_text'),str):name='write_file';args={'filepath':filepath,'content':args['file_text']}
  elif command=='view':
   bounds=args.get('view_range')
   if bounds is None:command='cat -- '+shlex.quote(filepath)
   elif isinstance(bounds,list) and len(bounds)==2 and all(isinstance(x,int) for x in bounds) and bounds[0]>=1 and (bounds[1]==-1 or bounds[1]>=bounds[0]):command='sed -n '+shlex.quote(str(bounds[0])+','+('$' if bounds[1]==-1 else str(bounds[1]))+'p')+' -- '+shlex.quote(filepath)
   else:raise ValueError('ambiguous view range')
   name='run_command';args={'command':command}
  else:raise ValueError('unsupported editor operation')
 else:raise ValueError('unsupported source tool')
 return {'id':call.get('id'),'type':'function','function':{'name':name,'arguments':args}}
for shard in sorted(SOURCE.glob('tool-*.parquet')):
 for batch in pq.ParquetFile(shard).iter_batches(batch_size=16):
  for row in batch.to_pylist():
   count('rows')
   if not row.get('resolved') or not row.get('patch'):continue
   if any(word in row.get('instance_id','').lower() for word in ['fastapi','requests','httpx','textualize','rich.']):count('competition_repository_overlap');continue
   try:
    messages=json.loads(row['messages']) if isinstance(row['messages'],str) else row['messages'];converted=[];submit_count=0
    pending=None
    for number,message in enumerate(messages):
     role=message['role'];content=text(message.get('content'));source_calls=message.get('tool_calls') or []
     # Older XML serialization has one explicit function and an adjacent user
     # observation. Preserve argument strings and bind by the recorded order.
     if role=='assistant' and not source_calls and '<function=' in content:
      matches=list(re.finditer(r'<function=([A-Za-z_][A-Za-z0-9_]*)>(.*?)</function>',content,re.S))
      if len(matches)!=1 or content[matches[0].end():].strip():raise ValueError('ambiguous_xml_action')
      match=matches[0];arguments={}
      for parameter in re.finditer(r'<parameter=([A-Za-z_][A-Za-z0-9_]*)>(.*?)</parameter>',match.group(2),re.S):
       name,value=parameter.groups()
       if name in arguments:raise ValueError('duplicate_xml_argument')
       if name in {'view_range','insert_line'}:value=json.loads(value)
       arguments[name]=value
      source_calls=[{'id':'source_xml_'+str(number),'function':{'name':match.group(1),'arguments':arguments}}]
      content=content[:match.start()]
     if role=='user' and content.startswith('OBSERVATION:') and pending:
      role='tool';message={**message,'tool_call_id':pending}
     entry={'role':role,'content':content}
     if role=='user':entry['content']=content.replace('/testbed','/workspace')
     if source_calls:
      if pending:raise ValueError('unpaired_prior_action')
      if len(source_calls)!=1:raise ValueError('parallel_source_calls_not_supported')
      calls=[convert(c) for c in source_calls]
      if not calls[0]['id']:calls[0]['id']='source_call_'+str(number)
      submit_count+=sum(c['function']['name']=='submit_patch' for c in calls)
      entry['tool_calls']=calls;pending=calls[0]['id']
     if role=='tool':
      source_ids=message.get('tool_call_ids') or []
      call_id=message.get('tool_call_id')
      if call_id is None and len(source_ids)==1:call_id=source_ids[0]
      if call_id!=pending:raise ValueError('observation_action_id_mismatch')
      entry['tool_call_id']=call_id;pending=None
     converted.append(entry)
    if submit_count!=1:raise ValueError('multiple_or_missing_submit')
    record={'task_id':row['instance_id'],'messages':converted,'data_role':'EXTERNAL_SOURCE_VERIFIED_TOOL_CONVERSION','source_reported_resolved':True,'source_model':row.get('model'),'source_trajectory_id':row.get('traj_id'),'source_shard':shard.name,'source_patch_sha256':hashlib.sha256(row['patch'].encode()).hexdigest(),'source_row_sha256':hashlib.sha256(json.dumps(row,sort_keys=True).encode()).hexdigest(),'raw_observations_preserved':True,'native_runtime_replay_verified':False,'task_snapshot_provenance_valid':False,'training_eligible':False}
    _,errors,_=process_record(record,normalize=False)
    if errors:raise ValueError('invalid_native_schema')
    key=hashlib.sha256((row['instance_id']+'\n'+str(row.get('traj_id'))).encode()).hexdigest();(OUT/(key+'.json')).write_text(json.dumps(record));accepted.append({'path':key+'.json','task_id':row['instance_id'],'training_eligible':False});count('mechanically_converted')
   except (ValueError,KeyError,TypeError) as error:count(str(error))
(OUT/'manifest.json').write_text(json.dumps({'source_manifest_sha256':hashlib.sha256((SOURCE/'manifest.pre_download.json').read_bytes()).hexdigest(),'counts':counts,'records':accepted,'training_ready':False,'remaining':['published task image and mutation linkage','observation fidelity and context audit','native replay sampling','task-disjoint pilot split']},indent=2))
print(json.dumps(counts),flush=True)
