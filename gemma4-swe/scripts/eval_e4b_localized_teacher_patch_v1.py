#!/usr/bin/env python3
"""Autoregressive localized patch test; neither autonomous SWE nor hidden PASS."""
import argparse,hashlib,importlib.util,json,subprocess,sys,tarfile,time,urllib.request,uuid
from pathlib import Path
R=Path(__file__).resolve().parents[2];D=R/'gemma4-swe/data/improvement_program_v1';DATA=D/'e4b_localized_teacher_patch_v1';sys.path.insert(0,str(R/'gemma4-swe/scripts'))
from sanitize_sft_tool_schema import process_record
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def request(path,body=None):
 req=urllib.request.Request('http://127.0.0.1:8000'+path,data=json.dumps(body).encode() if body else None,headers={'Content-Type':'application/json'});start=time.monotonic()
 with urllib.request.urlopen(req,timeout=180) as f:return json.load(f),time.monotonic()-start
ap=argparse.ArgumentParser();ap.add_argument('--container',default='vllm-gemma-e4b-v1');args=ap.parse_args();name='e4b_localized_patch_baseline_'+time.strftime('%Y%m%dT%H%M%SZ',time.gmtime())+'_'+uuid.uuid4().hex[:6];O=R/'results/improvement_program_v1'/name;O.mkdir();manifest=json.loads((DATA/'manifest.json').read_text());runtime=json.loads(subprocess.check_output(['docker','inspect',args.container],text=True))[0]
assert '--enable-lora' not in runtime['Config']['Cmd'],'This evaluation is frozen base-only'
spec=importlib.util.spec_from_file_location('tr',R/'gemma4-swe/train/train_lora.py');tr=importlib.util.module_from_spec(spec);spec.loader.exec_module(tr);tools=tr._strip_tool_descriptions(tr._runtime_tool_schemas());tool=next(t for t in tools if t['function']['name']=='edit_file')
pre={'pre_run':True,'objective':'localized patch reconstruction from supplied source, not autonomous solving','checkpoint_sha256':manifest['baseline_checkpoint_sha256'],'script_sha256':sha(Path(__file__)),'dataset_manifest_sha256':sha(DATA/'manifest.json'),'dataset_files':manifest['rows'],'sampling':{'temperature':0,'max_tokens':768,'seed':1337,'enable_thinking':False},'tools':[tool],'container_image':runtime['Image'],'container_cmd':runtime['Config']['Cmd'],'clean_heldout_used':False,'training_performed':False};(O/'manifest.pre_run.json').write_text(json.dumps(pre,indent=2));print(O,flush=True)
start=time.monotonic()
while time.monotonic()-start<900:
 try:
  models,_=request('/v1/models')
  if any(m['id']=='gemma-4-e4b-it-qat-w4a16-ct' for m in models['data']):break
 except Exception:pass
 time.sleep(10)
else:raise RuntimeError('base runtime unavailable')
base=json.loads((D/'e4b_full_development_baseline_v1_result.json').read_text());snapshots=json.loads((R/base['run']/'manifest.pre_run.json').read_text())['task_snapshots'];rows=[]
for item in manifest['rows']:
 record=json.loads((DATA/item['path']).read_text());assert sha(DATA/item['path'])==item['sha256'];tid=record['task_id'];target=record['messages'][-1]['tool_calls'][0]['function']['arguments'];snapshot=R/snapshots[tid]['path'];assert sha(snapshot)==record['provenance']['snapshot_sha256']
 with tarfile.open(snapshot) as archive:
  member=next(m for m in archive.getmembers() if m.isfile() and m.name.endswith('/'+target['filepath']));before=archive.extractfile(member).read().decode()
 assert hashlib.sha256(before.encode()).hexdigest()==record['provenance']['original_file_sha256']
 payload={'model':'gemma-4-e4b-it-qat-w4a16-ct','messages':record['messages'][:2],'tools':[tool],'tool_choice':'auto','temperature':0,'max_tokens':768,'seed':1337,'chat_template_kwargs':{'enable_thinking':False}}
 row={'task_id':tid,'example_id':item['example_id'],'split':item['split'],'exact_expected_file_state':False,'localization_supplied':True,'no_target_answer_sent':True}
 try:
  response,latency=request('/v1/chat/completions',payload);(O/(item['example_id'].replace(':','_')+'.response.json')).write_text(json.dumps(response,indent=2));choice=response['choices'][0];message=choice['message'];calls=message.get('tool_calls') or [];_,errors,_=process_record({'messages':[message]},normalize=False);row.update(latency_s=latency,finish_reason=choice.get('finish_reason'),usage=response.get('usage'),tool_calls=len(calls),schema_errors=errors,completion_chars=len(message.get('content') or ''))
  if len(calls)==1 and not errors and calls[0]['function']['name']=='edit_file':
   action=calls[0]['function']['arguments'];action=json.loads(action) if isinstance(action,str) else action
   if action['filepath']==target['filepath'] and before.count(action['old_string'])==1:
    after=before.replace(action['old_string'],action['new_string'],1);row['generated_file_sha256']=hashlib.sha256(after.encode()).hexdigest();row['exact_expected_file_state']=row['generated_file_sha256']==record['provenance']['expected_file_sha256']
 except Exception as error:row['infrastructure_error']=str(error)
 rows.append(row);(O/'results.json').write_text(json.dumps(rows,indent=2));print(json.dumps(row),flush=True)
report={'objective':'localized patch reconstruction; not SWE solve rate','rows':rows,'overall_exact':sum(r['exact_expected_file_state'] for r in rows),'examples':len(rows),'train_task_examples_exact':sum(r['exact_expected_file_state'] for r in rows if r['split']=='train'),'holdout_examples_exact':sum(r['exact_expected_file_state'] for r in rows if r['split']=='internal_holdout'),'limitations':['Teacher target-aware localization supplied','Exact file-state equality rejects semantically equivalent alternative fixes','No hidden evaluator PASS claimed','Baseline only; no learning attribution']};(O/'report.json').write_text(json.dumps(report,indent=2));print('DONE',O,flush=True)
