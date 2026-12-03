#!/usr/bin/env python3
"""Verified teacher patches as explicitly localized edit supervision.

Not an agent trajectory: issue + actual before source -> edit_file. No fake
reads/tests/submits, gold patches, or solver rationale. Originals stay intact.
"""
import ast,difflib,hashlib,importlib.util,json,subprocess,sys,tarfile,tempfile,time
from pathlib import Path,PurePosixPath
R=Path(__file__).resolve().parents[2];D=R/'gemma4-swe/data/improvement_program_v1';O=D/'e4b_localized_teacher_patch_v1';B=R/'gemma4-swe/data/teacher_acquisition_v1';sys.path.insert(0,str(R/'gemma4-swe/scripts'))
from sanitize_sft_tool_schema import process_record
from transformers import AutoTokenizer
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def main():
 assert not O.exists(),'Refusing overwrite';O.mkdir();(O/'train').mkdir();(O/'internal_holdout').mkdir()
 audited=json.loads((D/'existing_teaching_for_e4b_v1.json').read_text());base=json.loads((D/'e4b_full_development_baseline_v1_result.json').read_text());pre=json.loads((R/base['run']/'manifest.pre_run.json').read_text());fixed=json.loads((D/'e4b_patch_decision_pilot_v2/dataset_manifest.json').read_text());reserved=set(fixed['historical_holdouts_excluded_from_training'])|set(fixed['acquisition_internal_holdout'])|set(fixed['preservation_internal_holdout']);clean=set(json.loads((R/'gemma4-swe/data/splits/clean_heldout.json').read_text())['tasks'])
 # Only legitimate issue text is used. Reference patch/test_patch are not targets.
 issues={d['instance_id']:d['problem_statement'] for line in (R/'gemma-4-developer-agent/tasks.jsonl').read_text().splitlines() if line.strip() for d in [json.loads(line)]}
 spec=importlib.util.spec_from_file_location('tr',R/'gemma4-swe/train/train_lora.py');tr=importlib.util.module_from_spec(spec);spec.loader.exec_module(tr);tok=AutoTokenizer.from_pretrained(R/'models/gemma-4-E4B-it-qat-w4a16-ct',local_files_only=True);schemas=tr._strip_tool_descriptions(tr._runtime_tool_schemas());rows=[];excluded=[]
 for row in audited['rows']:
  tid=row['task_id']
  if tid in clean or not row['private_replay_pass_same_patch'] or row['E4B_full_baseline']!='FAIL':continue
  split='internal_holdout' if tid in reserved else 'train';raw=B/'teacher_acquisition_raw_v1'/tid;patch=raw/'final.diff';snapshot=R/pre['task_snapshots'][tid]['path'];replay=json.loads((R/'results/improvement_program_v1/teacher_patch_exact_revalidation_v1'/f'{tid}.json').read_text())
  try:
   assert row['canonical_no_gold'] is True and row['canonical_oracle_exposed'] is False
   assert sha(patch)==row['raw_patch_sha256'] and sha(snapshot)==replay['task_snapshot_sha256']
   text=patch.read_text();oldpaths=[s[6:] for s in text.splitlines() if s.startswith('--- a/')];newpaths=[s[6:] for s in text.splitlines() if s.startswith('+++ b/')];assert oldpaths==newpaths and oldpaths,'requires separate file-operation handling'
   assert not any(s in text for s in ['rename from ','rename to ','GIT binary patch','--- /dev/null','+++ /dev/null'])
   paths=list(dict.fromkeys(oldpaths));assert all(not PurePosixPath(p).is_absolute() and '..' not in PurePosixPath(p).parts for p in paths)
   with tempfile.TemporaryDirectory() as temporary,tarfile.open(snapshot) as archive:
    before={}
    for path in paths:
     members=[m for m in archive.getmembers() if m.name.endswith('/'+path) and m.isfile()];assert len(members)==1,(path,len(members));content=archive.extractfile(members[0]).read().decode();before[path]=content;target=Path(temporary)/path;target.parent.mkdir(parents=True,exist_ok=True);target.write_text(content)
    subprocess.run(['patch','--batch','--fuzz=0','-p1','-i',str(patch)],cwd=temporary,check=True,capture_output=True)
    taskrows=[]
    for number,path in enumerate(paths):
     original=before[path];after=(Path(temporary)/path).read_text();a=original.splitlines(keepends=True);b=after.splitlines(keepends=True);ops=[x for x in difflib.SequenceMatcher(a=a,b=b,autojunk=False).get_opcodes() if x[0]!='equal'];assert ops,'empty change';start=min(x[1] for x in ops);end=max(x[2] for x in ops)
     # Include exact unchanged boundaries, even for a pure insertion.
     left=max(0,start-3);right=min(len(a),end+3);old=''.join(a[left:right]);assert old and original.count(old)==1,'ambiguous edit window';prefix=''.join(a[:left]);suffix=''.join(a[right:]);assert after.startswith(prefix) and (not suffix or after.endswith(suffix));new=after[len(prefix):len(after)-len(suffix) if suffix else len(after)];assert original.replace(old,new,1)==after
     if path.endswith('.py'):ast.parse(after)
     context=''.join(a[max(0,left-25):min(len(a),right+25)])
     messages=[{'role':'system','content':'Fix the supplied code for the issue using edit_file. The relevant file and actual base-source excerpt are provided. Return one edit_file call with filepath, old_string and new_string. Do not claim to have investigated, tested, or submitted.'},{'role':'user','content':f'Issue:\n{issues[tid]}\n\nRelevant file: {path}\nActual before-source excerpt:\n```python\n{context}\n```'},{'role':'assistant','content':'','tool_calls':[{'id':f'edit_{number}','type':'function','function':{'name':'edit_file','arguments':{'filepath':path,'old_string':old,'new_string':new}}}]}]
     record={'task_id':tid,'example_id':f'{tid}:file_{number}','objective':'localized_teacher_patch','split':split,'messages':messages,'provenance':{'source':'verified_genuine_teacher_final_patch','source_patch_sha256':sha(patch),'snapshot_sha256':sha(snapshot),'canonical_metadata_sha256':sha(raw/'meta.json'),'teacher_attempt':json.loads((raw/'meta.json').read_text())['attempt'],'private_replay_same_patch':True,'gold_exposed':False,'localization_supplied':True,'target_informed_context_selection':True,'autonomous_agent_trajectory':False,'synthetic_tool_results':False,'training_eligible_for_agent_objective':False,'training_eligible_for_localized_patch_objective':split=='train','original_file_sha256':hashlib.sha256(original.encode()).hexdigest(),'expected_file_sha256':hashlib.sha256(after.encode()).hexdigest(),'old_holdout_protected':tid in reserved}}
     _,errors,_=process_record(record,normalize=False);assert not errors,errors;ids,mask=tr.render_messages(tok,messages,False,schemas);assert len(ids)<=8192 and sum(mask)<=768,('token_budget',len(ids),sum(mask));p=O/split/f'{tid}__file_{number}.json';taskrows.append((p,record,{'task_id':tid,'example_id':record['example_id'],'path':str(p.relative_to(O)),'split':split,'tokens':len(ids),'supervised_tokens':sum(mask)}))
    # All files for a task must qualify; never silently label a partial multi-file fix complete.
    for p,record,summary in taskrows:p.write_text(json.dumps(record,indent=2)+'\n');summary['sha256']=sha(p);rows.append(summary)
  except (AssertionError,subprocess.CalledProcessError,UnicodeError,SyntaxError) as error:excluded.append({'task_id':tid,'reason':str(error),'split':split})
 manifest={'dataset':'e4b_localized_teacher_patch_v1','created_utc':time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime()),'builder_sha256':sha(Path(__file__)),'objective':'localized patch generation; explicitly not full agent SFT','gold_reference_patches_used':False,'no_fake_tool_history':True,'localization_supplied':True,'context_selection':'teacher target-aware source window; evaluates editing with supplied localization, not file discovery','baseline_checkpoint_sha256':base['checkpoint_sha256'],'protected_internal_task_ids':sorted(reserved),'rows':rows,'excluded':excluded,'train_task_ids':sorted({r['task_id'] for r in rows if r['split']=='train'}),'internal_holdout_task_ids':sorted({r['task_id'] for r in rows if r['split']=='internal_holdout'}),'max_context_tokens':8192,'max_supervised_tokens':768,'training_started':False};assert not set(manifest['train_task_ids'])&reserved;assert not set(manifest['train_task_ids'])&clean;(O/'manifest.json').write_text(json.dumps(manifest,indent=2)+'\n');print(json.dumps({k:v for k,v in manifest.items() if k not in ['rows','protected_internal_task_ids']},indent=2))
if __name__=='__main__':main()
