"""Compare base and trained serving on authentic known-training prefixes."""
import hashlib,importlib.util,json,time,urllib.request
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'results/improvement_program_v1/reference33_known_actions_v3'
OUT.mkdir(exist_ok=False)
for _ in range(180):
    try:
        with urllib.request.urlopen('http://127.0.0.1:8002/v1/models',timeout=3) as response:models=json.load(response)
        if 'swe_lora' in {m['id'] for m in models['data']}:break
    except Exception:pass
    time.sleep(5)
else:raise RuntimeError('Diagnostic runtime did not become ready')
spec=importlib.util.spec_from_file_location('trainer',ROOT/'gemma4-swe/train/train_lora.py');tr=importlib.util.module_from_spec(spec);spec.loader.exec_module(tr)
source=ROOT/'results/improvement_program_v1/e4b_reference_full_32k_v2_checkpointed/dataset_snapshot/rich_3905.json'
record=json.loads(source.read_text());messages=record['messages'];messages[0]={'role':'system','content':(ROOT/'gemma4-swe/data/improvement_program_v1/agent_tool_knowledge_v1.md').read_text()}
schemas=tr._strip_tool_descriptions(tr._runtime_tool_schemas())
selected=[]
for tool in ['read_file','edit_file','submit_patch']:
 index=next(i for i,m in enumerate(messages) if m.get('loss') is not False and any(c['function']['name']==tool for c in m.get('tool_calls',[])))
 selected.append((tool,index))
(OUT/'manifest.pre_run.json').write_text(json.dumps({'training_task':'rich_3905','source_sha256':hashlib.sha256(source.read_bytes()).hexdigest(),'task_is_training_exposed':True,'purpose':'serialization and known-action learning diagnostic','generalization_test':False,'target_actions':selected,'models':['gemma-4-e4b-it-qat-w4a16-ct','swe_lora']},indent=2))
rows=[]
for tool,index in selected:
 prefix=[{k:v for k,v in m.items() if k!='loss'} for m in messages[:index]]
 for message in prefix:
  if message.get('tool_calls'):
   message['tool_calls']=json.loads(json.dumps(message['tool_calls']))
   for call in message['tool_calls']:
    if not isinstance(call['function']['arguments'],str):call['function']['arguments']=json.dumps(call['function']['arguments'])
 for model in ['gemma-4-e4b-it-qat-w4a16-ct','swe_lora']:
  payload={'model':model,'messages':prefix,'tools':schemas,'temperature':0,'seed':1337,'max_tokens':768,'chat_template_kwargs':{'enable_thinking':False}}
  req=urllib.request.Request('http://127.0.0.1:8002/v1/chat/completions',data=json.dumps(payload).encode(),headers={'Content-Type':'application/json'})
  started=time.monotonic()
  try:
   with urllib.request.urlopen(req,timeout=180) as response:result=json.load(response)
   calls=result['choices'][0]['message'].get('tool_calls') or []
   row={'model':model,'target_tool':tool,'predicted_tools':[c['function']['name'] for c in calls],'expected_tool_predicted':len(calls)==1 and calls[0]['function']['name']==tool,'response':result}
  except Exception as error:row={'model':model,'target_tool':tool,'error':repr(error),'error_body':error.read().decode() if hasattr(error,'read') else ''}
  row['seconds']=time.monotonic()-started;rows.append(row)
  (OUT/'results.json').write_text(json.dumps(rows,indent=2));print({k:v for k,v in row.items() if k!='response'},flush=True)
(OUT/'status.json').write_text(json.dumps({'stage':'complete','cases':len(rows)}))
