#!/usr/bin/env python3
"""Evaluate actual before/after canary generations, not just teacher-forced loss."""
import argparse,difflib,hashlib,json,re,sys,tarfile
from pathlib import Path
R=Path(__file__).resolve().parents[2];D=R/'gemma4-swe/data/improvement_program_v1';sys.path.insert(0,str(R/'gemma4-swe/scripts'));sys.path.insert(0,str(R/'local_verify'))
from sanitize_sft_tool_schema import validate_tool_call
from replay_training_patch_pair_v1 import replay,prepare_wheels,sha
QUOTE='<|"|>'
def parse_native_call(text):
 matches=list(re.finditer(r'<\|tool_call>call:([A-Za-z_][A-Za-z_0-9]*)\{(.*?)\}<tool_call\|>',text,flags=re.S))
 if len(matches)!=1:raise ValueError('expected one complete native tool call')
 name=matches[0].group(1);body=matches[0].group(2);arguments={};index=0
 while index<len(body):
  match=re.match(r'\s*([A-Za-z_][A-Za-z_0-9]*):\s*',body[index:])
  if not match:raise ValueError('invalid native argument key')
  key=match.group(1);index+=match.end()
  if key in arguments:raise ValueError('duplicate argument key')
  if body.startswith(QUOTE,index):
   end=body.find(QUOTE,index+len(QUOTE))
   if end<0:raise ValueError('unterminated native string')
   arguments[key]=body[index+len(QUOTE):end];index=end+len(QUOTE)
  else:
   end=body.find(',',index);end=len(body) if end<0 else end;arguments[key]=json.loads(body[index:end]);index=end
  while index<len(body) and body[index].isspace():index+=1
  if index<len(body):
   if body[index]!=',':raise ValueError('expected argument separator')
   index+=1
 call={'type':'function','function':{'name':name,'arguments':arguments}};normalized,_,_=validate_tool_call(call,normalize=False);return normalized

def main():
 ap=argparse.ArgumentParser();ap.add_argument('run',type=Path);args=ap.parse_args();run=args.run.resolve();output=run/'generated_patch_validation_v1';assert not output.exists();output.mkdir();manifest=json.loads((run/'manifest.pre_run.json').read_text());assert manifest['task_ids']==['fastapi_14356'] and manifest['deployable'] is False;record_path=R/'gemma4-swe/data/improvement_program_v1/e4b_localized_teacher_patch_v2/train/fastapi_14356__file_0.json';record=json.loads(record_path.read_text());assert manifest['data_sha256'][str(record_path.relative_to(R))]==sha(record_path);target=record['messages'][-1]['tool_calls'][0]['function']['arguments'];base=json.loads((D/'e4b_full_development_baseline_v1_result.json').read_text());snapshot_pre=json.loads((R/base['run']/'manifest.pre_run.json').read_text());snapshot=R/snapshot_pre['task_snapshots']['fastapi_14356']['path'];assert sha(snapshot)==record['provenance']['snapshot_sha256']
 with tarfile.open(snapshot) as archive:
  member=next(m for m in archive.getmembers() if m.isfile() and m.name.endswith('/'+target['filepath']));before=archive.extractfile(member).read().decode()
 assert hashlib.sha256(before.encode()).hexdigest()==record['provenance']['original_file_sha256'];wheels=prepare_wheels(output/'wheels');rows=[]
 (output/'manifest.pre_run.json').write_text(json.dumps({'purpose':'private evaluation of localized, training-exposed canary generations; no generalization claim','canary_manifest_sha256':sha(run/'manifest.pre_run.json'),'dataset_sha256':sha(record_path),'snapshot_sha256':sha(snapshot),'script_sha256':sha(Path(__file__)),'gold_given_to_solver':False,'weights_exported':False},indent=2)+'\n')
 for phase in ['before','after']:
  generation_path=run/f'generation_{phase}.json';generation=json.loads(generation_path.read_text());row={'phase':phase,'generation_sha256':sha(generation_path),'private_resolved':False,'tool_schema_valid':False,'training_exposure':True,'autonomous_solving':False}
  try:
   if 'generated' not in generation:raise ValueError(generation.get('generation_error','no generation'))
   call=parse_native_call(generation['generated']);assert call['function']['name']=='edit_file','wrong function';action=call['function']['arguments'];assert action['filepath']==target['filepath'],'wrong file';count=before.count(action['old_string']);assert count>0 and (count==1 or action.get('allow_multiple') is True),'old_string does not match allowed multiplicity';after=before.replace(action['old_string'],action['new_string'],-1 if action.get('allow_multiple') else 1);row['tool_schema_valid']=True;row['exact_teacher_file_state']=hashlib.sha256(after.encode()).hexdigest()==record['provenance']['expected_file_sha256'];patch=output/f'{phase}.diff';patch.write_text(''.join(difflib.unified_diff(before.splitlines(keepends=True),after.splitlines(keepends=True),fromfile='a/'+action['filepath'],tofile='b/'+action['filepath'])));result=replay('fastapi_14356',patch,snapshot,output/phase,wheels,{'phase':phase,'canary_run':run.name,'generation_sha256':sha(generation_path),'training_exposure':True,'known_teacher_target_supervision':True,'after_model_weights_exported':False});row['private_resolved']=result['resolved'];row['patch_sha256']=sha(patch);row['evaluator']=result['evaluator_report']
  except Exception as error:row['validation_error']=str(error)
  rows.append(row);print(json.dumps(row),flush=True)
 report={'rows':rows,'training_exposure_only':True,'generalized_gain_claimed':False,'canary_report_sha256':sha(run/'report.json'),'decision_limit':'A post-training PASS proves only fitting of this single known localized training task, not an agent improvement.'};(output/'report.json').write_text(json.dumps(report,indent=2)+'\n');(D/'e4b_single_patch_canary_v1_result.json').write_text(json.dumps({'run':str(run.relative_to(R)),**report},indent=2)+'\n')
if __name__=='__main__':main()
