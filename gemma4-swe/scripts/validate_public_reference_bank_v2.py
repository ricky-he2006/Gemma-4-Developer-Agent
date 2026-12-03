#!/usr/bin/env python3
"""Validate all permitted reference targets, then create explicit oracle edit labels.

Runs after live model experiments. Never calls a solver, trains a model,
uses parent Git, edits old datasets, or processes protected evaluation tasks.
Large/ambiguous operations fail closed instead of producing partial fixes.
"""
import ast,difflib,hashlib,importlib.util,json,os,subprocess,sys,tarfile,tempfile,time
from pathlib import Path
R=Path(__file__).resolve().parents[2];D=R/'gemma4-swe/data/improvement_program_v1';BANK=D/'public_reference_patch_bank_v3';J=R/'results/improvement_program_v1/public_reference_validation_v2';sys.path.insert(0,str(R/'local_verify'));sys.path.insert(0,str(R/'gemma4-swe/scripts'))
from replay_training_patch_pair_v1 import replay,prepare_wheels,sha
from sanitize_sft_tool_schema import process_record
from transformers import AutoTokenizer

def status(stage,**more):
 row={'stage':stage,'utc':time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime()),**more};(J/'status.json').write_text(json.dumps(row,indent=2));print(json.dumps(row),flush=True)

def make_examples(row,tr,tok,all_schemas):
 tid=row['task_id'];snapshot=R/row['snapshot_path'];patch=BANK/row['candidate_patch_path'];issue=json.loads((BANK/row['issue_path']).read_text())['problem_statement'];examples=[];files={}
 with tempfile.TemporaryDirectory(prefix='reference_pair_') as temporary,tarfile.open(snapshot) as archive:
  root=Path(temporary);assert not (root/'.git').exists();members={m.name:m for m in archive.getmembers()};before={}
  for op in row['operations']:
   assert not any(op[k] for k in ['rename','copy','mode_change','binary']),'operation requires dedicated supervision'
   assert op['old_path']==op['new_path'],'path-changing unified diff requires review';path=op['old_path'];assert '..' not in Path(path).parts and not Path(path).is_absolute();matches=[m for m in members.values() if m.name.endswith('/'+path)]
   assert len(matches)<=1,'ambiguous snapshot file'
   if matches:
    member=matches[0];assert member.isfile(),'symlink/non-regular operation requires review';text=archive.extractfile(member).read().decode();before[path]=text;p=root/path;p.parent.mkdir(parents=True,exist_ok=True);p.write_text(text);os.chmod(p,member.mode&0o777)
   else:before[path]=None
  # Explicit task-owned cwd and no Git invocation: parent repository cannot supply a patch.
  subprocess.run(['patch','--batch','--fuzz=0','-p1','-i',str(patch.resolve())],cwd=root,capture_output=True,check=True)
  for path,original in before.items():
   p=root/path;assert p.exists() and p.is_file(),'deletion/file-operation supervision requires review';after=p.read_text()
   if path.endswith('.py'):ast.parse(after)
   targets=[]
   if original is None or original=='':
    targets=[('write_file',{'filepath':path,'content':after},'File is absent in the exact base.' if original is None else 'File exists and is empty in the exact base.',None)]
   else:
    a=original.splitlines(keepends=True);b=after.splitlines(keepends=True);groups=list(difflib.SequenceMatcher(a=a,b=b,autojunk=False).get_grouped_opcodes(2));assert groups,'no actual file change';rebuilt=original;edits=[]
    for group in groups:
     lo,hi=group[0][1],group[-1][2];old=''.join(a[lo:hi]);new=''.join(b[group[0][3]:group[-1][4]]);assert old and original.count(old)==1,'ambiguous edit anchor';assert after,'empty-file/deletion intent requires review';context=''.join(a[max(0,lo-20):min(len(a),hi+20)]);targets.append(('edit_file',{'filepath':path,'old_string':old,'new_string':new},context,(lo,hi)));edits.append((old,new))
    for old,new in reversed(edits):assert rebuilt.count(old)==1;rebuilt=rebuilt.replace(old,new,1)
    assert rebuilt==after,'component set does not preserve whole reference final file'
   files[path]={'before_sha256':hashlib.sha256(original.encode()).hexdigest() if original is not None else None,'after_sha256':hashlib.sha256(after.encode()).hexdigest(),'operation':'add' if original is None else 'modify','component_count':len(targets)}
   for component,(name,args,context,lines) in enumerate(targets):
    example_id=f'{tid}:{path}:component_{component}';messages=[{'role':'system','content':'Apply the issue-related correction to the supplied actual source excerpt using the indicated file tool. This may be one component of a larger fix. Return a native tool call. Do not claim investigation, tests, or submission.'},{'role':'user','content':f'Issue:\n{issue}\n\nRelevant file: {path}\nSource state:\n```\n{context}\n```\nOperation: {name}'},{'role':'assistant','content':'','tool_calls':[{'id':'reference_edit','type':'function','function':{'name':name,'arguments':args}}]}];record={'task_id':tid,'example_id':example_id,'split':'train','objective':'reference_patch_component','data_role':'ORACLE_REFERENCE_PATCH_SUPERVISION','messages':messages,'provenance':{'gold_exposed':True,'oracle_reference_supervised':True,'genuine_teacher_trajectory':False,'autonomous_agent_trajectory':False,'synthetic_tool_observations':False,'localization_supplied':True,'target_informed_context_selection':True,'original_reference_patch_sha256':row['original_patch_sha256'],'curated_reference_patch_sha256':row['candidate_patch_sha256'],'snapshot_sha256':row['snapshot_sha256'],'source_issue_sha256':row['issue_sha256'],'whole_component_set_required':True,'individual_component_private_PASS_claimed':False,'training_gate_ready':False}}
    _,errors,_=process_record(record,normalize=False);assert not errors,errors;schema=[t for t in all_schemas if t['function']['name']==name];ids,mask=tr.render_messages(tok,messages,False,schema);assert len(ids)<=8192 and 0<sum(mask)<=768,('budget',path,component,len(ids),sum(mask));examples.append((record,{'task_id':tid,'example_id':example_id,'tokens':len(ids),'supervised_tokens':sum(mask),'component_file':path,'component_index':component}))
 return examples,files

def main():
 J.mkdir(exist_ok=False);stage=json.loads((BANK/'staging_manifest.json').read_text());assert stage['distinct_target_tasks']==78 and stage['training_started'] is False;(J/'manifest.pre_run.json').write_text(json.dumps({'script_sha256':sha(Path(__file__)),'staging_manifest_sha256':sha(BANK/'staging_manifest.json'),'task_ids':[r['task_id'] for r in stage['records']],'purpose':'reference-only patch pairing; explicitly oracle-supervised; no SFT','wait_for':'serving canary and broader prompt evaluation to finish','gold_given_to_solving_agent':False,'protected_training_allowed':False},indent=2));status('waiting_for_live_model_experiments');start=time.monotonic()
 while time.monotonic()-start<21600:
  p=R/'results/improvement_program_v1/e4b_serving_canary_v1/status.json'
  if p.exists():
   s=json.loads(p.read_text())
   if s['stage']=='complete':break
   if s['stage']=='STOPPED':raise RuntimeError('preceding model test stopped; review before reference-validation job')
  time.sleep(15)
 else:raise RuntimeError('prior experiment did not complete; no validation launched')
 assert sha(BANK/'staging_manifest.json')==json.loads((J/'manifest.pre_run.json').read_text())['staging_manifest_sha256'];wheels=prepare_wheels(J/'wheels');out=BANK/'validated_examples';out.mkdir(exist_ok=False);spec=importlib.util.spec_from_file_location('tr',R/'gemma4-swe/train/train_lora.py');tr=importlib.util.module_from_spec(spec);spec.loader.exec_module(tr);tok=AutoTokenizer.from_pretrained(R/'models/gemma-4-E4B-it-qat-w4a16-ct',local_files_only=True);schemas=tr._strip_tool_descriptions(tr._runtime_tool_schemas());results=[];records=[]
 for i,row in enumerate(stage['records']):
  tid=row['task_id'];status('validating_reference',task_id=tid,completed=i,total=78);assert tid not in stage['protected_dev_tasks'];snapshot=R/row['snapshot_path'];patch=BANK/row['candidate_patch_path'];assert sha(snapshot)==row['snapshot_sha256'] and sha(patch)==row['candidate_patch_sha256'];result={'task_id':tid,'data_role':'ORACLE_REFERENCE_PATCH_SUPERVISION','reference_private_verified':False,'training_examples_ready':False,'training_gate_ready':False}
  try:
   assert row['status']=='pending_reference_patch_validation' and row['candidate_patch_bytes']>0
   ev=replay(tid,patch,snapshot,J/'replays'/tid,wheels,{'role':'ORACLE_REFERENCE_PATCH_SUPERVISION','original_reference_sha256':row['original_patch_sha256'],'curated_reference_sha256':row['candidate_patch_sha256'],'genuine_teacher':False,'no_solving_agent_called':True});result['reference_private_verified']=ev['resolved'];result['evaluator_result_path']=str((J/'replays'/tid/'result.json').relative_to(R));result['evaluator_error']=ev['evaluator_report'].get('error');result['junit']=ev['evaluator_report'].get('junit')
   if not ev['resolved']:result['status']='reference_not_verified_no_training'
   else:
    examples,files=make_examples(row,tr,tok,schemas);assert examples
    for index,(record,summary) in enumerate(examples):
     record['provenance']['reference_evaluator_result_path']=result['evaluator_result_path'];p=out/f'{tid}__component_{index}.json';p.write_text(json.dumps(record,indent=2)+'\n');summary.update(path=str(p.relative_to(BANK)),sha256=sha(p));records.append(summary)
    result.update(training_examples_ready=True,component_examples=len(examples),exact_final_file_states=files,status='reference_components_prepared_oracle_gate_not_ready')
  except Exception as error:result['status']='needs_review_no_training';result['error']=str(error)
  results.append(result);manifest={'bank':'public_reference_patch_bank_v3','data_role':'ORACLE_REFERENCE_PATCH_SUPERVISION','target_tasks':78,'validated_tasks':len(results),'reference_private_PASS':sum(r['reference_private_verified'] for r in results),'component_ready_distinct_tasks':sum(r['training_examples_ready'] for r in results),'component_examples':len(records),'records':records,'tasks':results,'training_gate_ready':False,'training_started':False,'genuine_teacher_trajectories':0,'clean_heldout_used':False,'protected_dev_used':False,'complete':len(results)==78};(BANK/'validation_manifest.json').write_text(json.dumps(manifest,indent=2)+'\n');print(json.dumps(result),flush=True)
 status('complete_no_training',reference_private_PASS=manifest['reference_private_PASS'],component_ready_tasks=manifest['component_ready_distinct_tasks'],examples=manifest['component_examples'])
 with (D/'progress.md').open('a') as f:f.write(f'\n\nReference bank validation completed: {manifest["reference_private_PASS"]}/78 reference patch pairs private-PASS; {manifest["component_ready_distinct_tasks"]} tasks yield {manifest["component_examples"]} budget-valid component examples. Explicit ORACLE_REFERENCE_PATCH_SUPERVISION, separate from23-task genuine teacher bank. No SFT and no protected-task use. See public_reference_patch_bank_v2/validation_manifest.json.\n')
if __name__=='__main__':main()
