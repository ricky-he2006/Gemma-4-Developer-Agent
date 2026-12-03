"""Separate conditional edit learning from autonomous localization."""
import importlib.util,json,time,urllib.request,urllib.error
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];OUT=ROOT/'results/improvement_program_v1/targeted_conditional_edit_probe_v1';OUT.mkdir(exist_ok=False)
spec=importlib.util.spec_from_file_location('trainer',ROOT/'gemma4-swe/train/train_lora.py');tr=importlib.util.module_from_spec(spec);spec.loader.exec_module(tr)
split=json.loads((ROOT/'results/improvement_program_v1/autonomous_targeted_experiment_v1/split.json').read_text());tasks=split['acquisition_train_ids'];schemas=tr._runtime_tool_schemas();rows=[]
(OUT/'manifest.pre_run.json').write_text(json.dumps({'task_ids':tasks,'training_exposed':True,'provided_context':'real teacher history before first edit, reference removed from system prompt','generalization_test':False},indent=2))
def normalize(args):
 if isinstance(args,str):args=json.loads(args)
 args=dict(args)
 if 'filepath' in args:args['filepath']=args['filepath'].removeprefix('/workspace/').removeprefix('./')
 args.pop('allow_multiple',None)
 return args
for task in tasks:
 record=json.loads((ROOT/'gemma4-swe/data/improvement_program_v1/reference_teacher_training_bank_v1'/task/'workflow.json').read_text());messages=record['messages'];messages[0]={'role':'system','content':(ROOT/'submissions/e4b_tool_protocol_prompt_v1/prompts/system.md').read_text()};index=next(i for i,m in enumerate(messages) if any(c['function']['name']=='edit_file' for c in m.get('tool_calls',[])));target=next(c['function'] for c in messages[index]['tool_calls'] if c['function']['name']=='edit_file');prefix=json.loads(json.dumps([{k:v for k,v in m.items() if k!='loss'} for m in messages[:index]]))
 for m in prefix:
  for c in m.get('tool_calls') or []:
   if not isinstance(c['function']['arguments'],str):c['function']['arguments']=json.dumps(c['function']['arguments'])
 for model in ['gemma-4-e4b-it-qat-w4a16-ct','swe_lora']:
  payload={'model':model,'messages':prefix,'tools':schemas,'temperature':0,'seed':1337,'max_tokens':2048,'chat_template_kwargs':{'enable_thinking':False}};request=urllib.request.Request('http://127.0.0.1:8002/v1/chat/completions',data=json.dumps(payload).encode(),headers={'Content-Type':'application/json'});start=time.monotonic()
  try:
   with urllib.request.urlopen(request,timeout=180) as response:data=json.load(response)
   calls=data['choices'][0]['message'].get('tool_calls') or [];exact=bool(len(calls)==1 and calls[0]['function']['name']=='edit_file' and normalize(calls[0]['function']['arguments'])==normalize(target['arguments']));row={'task_id':task,'model':model,'predicted_tools':[c['function']['name'] for c in calls],'exact_teacher_edit':exact,'response':data}
  except Exception as error:row={'task_id':task,'model':model,'error':str(error),'error_body':error.read().decode() if hasattr(error,'read') else ''}
  row['seconds']=time.monotonic()-start;rows.append(row);(OUT/'results.json').write_text(json.dumps(rows,indent=2));print({k:v for k,v in row.items() if k!='response'},flush=True)
(OUT/'status.json').write_text(json.dumps({'stage':'complete','generalization_claimed':False}))
