#!/usr/bin/env python3
"""After broader evaluation, prove fitted patch behavior survives native vLLM LoRA."""
import difflib,hashlib,json,subprocess,sys,tarfile,time,urllib.request
from pathlib import Path
R=Path(__file__).resolve().parents[2];D=R/'gemma4-swe/data/improvement_program_v1';J=R/'results/improvement_program_v1/e4b_serving_canary_v1';PY=R/'.venv/bin/python';MODEL=R/'models/gemma-4-E4B-it-qat-w4a16-ct';NAME='vllm-gemma-e4b-serving-canary-v1';sys.path.insert(0,str(R/'gemma4-swe/scripts'));sys.path.insert(0,str(R/'local_verify'))
from sanitize_sft_tool_schema import process_record
from replay_training_patch_pair_v1 import replay,prepare_wheels,sha

def state(stage,**more):
 row={'stage':stage,'utc':time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime()),**more};(J/'status.json').write_text(json.dumps(row,indent=2));print(json.dumps(row),flush=True)
def names():return subprocess.check_output(['docker','ps','--format','{{.Names}}'],text=True).splitlines()
def request(path,payload=None):
 req=urllib.request.Request('http://127.0.0.1:8000'+path,data=json.dumps(payload).encode() if payload else None,headers={'Content-Type':'application/json'});start=time.monotonic()
 with urllib.request.urlopen(req,timeout=180) as response:return json.load(response),time.monotonic()-start

def main():
 J.mkdir(exist_ok=False);child=R/'gemma4-swe/scripts/diagnose_e4b_serving_canary_v1.py';(J/'manifest.pre_run.json').write_text(json.dumps({'purpose':'single known training task HF-to-vLLM adapter-serving fidelity; NOT generalized agent gain','script_sha256':sha(Path(__file__)),'training_script_sha256':sha(child),'task_id':'fastapi_14356','training_example_exposed':True,'adapter_export':'diagnostic only, never a submission','wait_for':'e4b_tool_protocol_expansion_v2','no_expanded_bank_SFT':True,'clean_heldout_used':False},indent=2));state('waiting_for_broader_panel_to_finish');start=time.monotonic()
 while time.monotonic()-start<14400:
  p=R/'results/improvement_program_v1/e4b_tool_protocol_expansion_v2/status.json'
  if p.exists():
   prior=json.loads(p.read_text())
   if prior['stage']=='paired_evaluation_complete_pending_review':break
   if prior['stage']=='STOPPED':raise RuntimeError('prior evaluation stopped; no runtime changed')
  time.sleep(15)
 else:raise RuntimeError('prior panel did not finish')
 if any('vllm' in n and n!='vllm-gemma-e4b-v1' for n in names()):raise RuntimeError('unrelated runtime present')
 if 'vllm-gemma-e4b-v1' in names():subprocess.run(['docker','stop','-t','30','vllm-gemma-e4b-v1'],check=True)
 try:
  state('training_diagnostic_adapter_not_submission')
  with (J/'fit.log').open('w') as log:subprocess.run([str(PY),'-u',str(child)],cwd=R,stdout=log,stderr=subprocess.STDOUT,check=True,timeout=1800)
  outputs=[p for p in (R/'results/improvement_program_v1').glob('e4b_single_patch_serving_canary_*') if (p/'adapter_identity.json').exists()];assert len(outputs)==1;fit=outputs[0];adapter=fit/'diagnostic_adapter';identity=json.loads((fit/'adapter_identity.json').read_text());assert sha(adapter/'adapter_model.safetensors')==identity['weights_sha256'];parent=json.loads((fit/'manifest.pre_run.json').read_text());assert parent['base_sha256']=='19d89d2a4b3e401a3eae75ec08ab112810421a036c91d8c8226b686be7fe0c5d'
  if any('vllm' in n for n in names()):raise RuntimeError('another runtime started during fitting; leave it untouched')
  image=json.loads(subprocess.check_output(['docker','inspect','vllm-gemma-e4b-v1'],text=True))[0]['Image'];command=['docker','run','-d','--name',NAME,'--gpus','all','--ipc','host','--security-opt','label=disable','--shm-size','8g','-p','8000:8000','-v',f'{MODEL}:/model:ro','-v',f'{adapter}:/adapters/fit_probe:ro',image,'/model','--served-model-name','gemma-4-e4b-it-qat-w4a16-ct','--host','0.0.0.0','--port','8000','--gpu-memory-utilization','0.70','--max-model-len','32768','--dtype','bfloat16','--tensor-parallel-size','1','--enable-auto-tool-choice','--tool-call-parser','gemma4','--reasoning-parser','gemma4','--enable-lora','--lora-modules','fit_probe=/adapters/fit_probe','--max-lora-rank','128'];(J/'runtime.pre_launch.json').write_text(json.dumps({'command':command,'adapter':identity,'base_weights_sha256':parent['base_sha256'],'fit_manifest_sha256':sha(fit/'manifest.pre_run.json')},indent=2));subprocess.run(command,check=True);state('loading_native_LoRA_runtime');start=time.monotonic()
  while time.monotonic()-start<900:
   try:
    models,_=request('/v1/models')
    if {'gemma-4-e4b-it-qat-w4a16-ct','fit_probe'}<=set(m['id'] for m in models['data']):break
   except Exception:pass
   time.sleep(10)
  else:raise RuntimeError('serving canary runtime unavailable')
  record_path=R/'gemma4-swe/data/improvement_program_v1/e4b_localized_teacher_patch_v2/train/fastapi_14356__file_0.json';record=json.loads(record_path.read_text());assert parent['data_sha256'][str(record_path.relative_to(R))]==sha(record_path);target=record['messages'][-1]['tool_calls'][0]['function']['arguments'];snapshot=R/'gemma-4-developer-agent/snapshots/fastapi_14356.tgz';assert sha(snapshot)==record['provenance']['snapshot_sha256']
  with tarfile.open(snapshot) as archive:
   member=next(m for m in archive.getmembers() if m.isfile() and m.name.endswith('/'+target['filepath']));before=archive.extractfile(member).read().decode()
  import importlib.util
  spec=importlib.util.spec_from_file_location('tr',R/'gemma4-swe/train/train_lora.py');tr=importlib.util.module_from_spec(spec);spec.loader.exec_module(tr);tools=[t for t in tr._strip_tool_descriptions(tr._runtime_tool_schemas()) if t['function']['name']=='edit_file'];wheels=prepare_wheels(J/'wheels');results=[]
  state('comparing_base_and_fitted_alias_same_runtime')
  for phase,model in [('base','gemma-4-e4b-it-qat-w4a16-ct'),('fitted','fit_probe')]:
   payload={'model':model,'messages':record['messages'][:2],'tools':tools,'tool_choice':'auto','temperature':0,'seed':1337,'max_tokens':768,'chat_template_kwargs':{'enable_thinking':False}};(J/f'{phase}.request.json').write_text(json.dumps(payload,indent=2));response,latency=request('/v1/chat/completions',payload);rp=J/f'{phase}.response.json';rp.write_text(json.dumps(response,indent=2));message=response['choices'][0]['message'];calls=message.get('tool_calls') or [];_,errors,_=process_record({'messages':[message]},normalize=False);row={'phase':phase,'model':model,'latency_s':latency,'finish_reason':response['choices'][0].get('finish_reason'),'usage':response.get('usage'),'schema_errors':errors,'private_resolved':False,'generation_sha256':sha(rp)}
   if len(calls)==1 and not errors and calls[0]['function']['name']=='edit_file':
    a=calls[0]['function']['arguments'];a=json.loads(a) if isinstance(a,str) else a
    if a['filepath']==target['filepath'] and before.count(a['old_string'])==1:
     after=before.replace(a['old_string'],a['new_string'],1);patch=J/f'{phase}.diff';patch.write_text(''.join(difflib.unified_diff(before.splitlines(keepends=True),after.splitlines(keepends=True),fromfile='a/'+a['filepath'],tofile='b/'+a['filepath'])));row['exact_teacher_file_state']=hashlib.sha256(after.encode()).hexdigest()==record['provenance']['expected_file_sha256'];ev=replay('fastapi_14356',patch,snapshot,J/f'{phase}_replay',wheels,{'phase':phase,'model':model,'adapter_sha256':identity['weights_sha256'] if phase=='fitted' else None,'response_sha256':sha(rp),'training_exposed':True});row['private_resolved']=ev['resolved'];row['evaluator']=ev['evaluator_report']
   results.append(row);(J/'results.json').write_text(json.dumps(results,indent=2));print(json.dumps(row),flush=True)
  report={'decision':'SERVING_FIT_CONFIRMED' if results[1]['private_resolved'] and not results[0]['private_resolved'] else 'SERVING_FIT_NOT_ESTABLISHED','rows':results,'adapter_identity':identity,'fit_run':str(fit.relative_to(R)),'train_case_only':True,'generalization_claimed':False,'deployable':False,'expanded_bank_trained':False};(D/'e4b_serving_canary_v1_result.json').write_text(json.dumps(report,indent=2));state('complete',decision=report['decision'])
 except Exception as error:state('STOPPED',error=str(error));raise
 finally:
  if NAME in names():subprocess.run(['docker','stop','-t','30',NAME],check=True)
  if not any('vllm' in n for n in names()):subprocess.run(['docker','start','vllm-gemma-e4b-v1'],check=True)
if __name__=='__main__':main()
