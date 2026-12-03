#!/usr/bin/env python3
"""Stage permitted public DEVELOPMENT reference patches, explicitly oracle-labelled.

No solving agent is called, no tool workflow is invented, and no SFT runs.
Validation and example generation happen in a separate non-overlapping job.
"""
import hashlib,importlib.util,json,re,shlex,time
from pathlib import Path,PurePosixPath
R=Path(__file__).resolve().parents[2];D=R/'gemma4-swe/data/improvement_program_v1';O=D/'public_reference_patch_bank_v2'
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def sections(text):
 parts=text.split('diff --git ')
 if len(parts)<2:
  headers=list(re.finditer(r'(?m)^--- ([^\n]+)\n\+\+\+ ([^\n]+)\n(?=@@ )',text))
  if not headers:raise ValueError('reference has no recognized unified file headers')
  output=[]
  for i,match in enumerate(headers):
   old,new=(x.split('\t')[0] for x in match.groups());assert old.startswith('a/') or old=='/dev/null';assert new.startswith('b/') or new=='/dev/null';a=old[2:] if old.startswith('a/') else None;b=new[2:] if new.startswith('b/') else None;assert a or b;paths=[a or b,b or a];assert all(not PurePosixPath(p).is_absolute() and '..' not in PurePosixPath(p).parts for p in paths);section=text[match.start():headers[i+1].start() if i+1<len(headers) else len(text)];output.append((section,paths))
  return output
 output=[]
 for part in parts[1:]:
  section='diff --git '+part;header=shlex.split(section.splitlines()[0]);assert len(header)==4 and header[:2]==['diff','--git'];assert header[2].startswith('a/') and header[3].startswith('b/');paths=[header[2][2:],header[3][2:]]
  assert all(not PurePosixPath(p).is_absolute() and '..' not in PurePosixPath(p).parts for p in paths),'unsafe patch path';output.append((section,paths))
 return output

def main():
 assert not O.exists(),'refusing overwrite';O.mkdir();(O/'targets').mkdir();split=json.loads((R/'local_verify/split.json').read_text());prior=json.loads((D/'e4b_next_teacher_bank_wave1/manifest.json').read_text());protected=set(prior['protected_task_ids']);clean=set(json.loads((R/'gemma4-swe/data/splits/clean_heldout.json').read_text())['tasks']);allowed=set(split['dev'])-protected-clean;assert len(allowed)==78 and not allowed&set(split['val']);base=json.loads((D/'e4b_full_development_baseline_v1_result.json').read_text());pre=json.loads((R/base['run']/'manifest.pre_run.json').read_text());spec=importlib.util.spec_from_file_location('evaluator',R/'local_verify/in_container.py');evaluator=importlib.util.module_from_spec(spec);spec.loader.exec_module(evaluator);records=[]
 for line in (R/'gemma-4-developer-agent/tasks.jsonl').read_text().splitlines():
  if not line.strip():continue
  task=json.loads(line);tid=task['instance_id']
  if tid not in allowed:continue
  folder=O/'targets'/tid;folder.mkdir();reference=task.get('patch') or '';full=folder/'original_reference.patch';full.write_text(reference);public={'task_id':tid,'repo':task['repo'],'base_commit':task['base_commit'],'problem_statement':task['problem_statement'],'hints_text':task.get('hints_text','')};issue=folder/'issue.json';issue.write_text(json.dumps(public,indent=2)+'\n');protected_test_paths=set(evaluator.patch_files(task.get('test_patch') or ''));kept=[];removed=[];operations=[];error=None
  try:
   for section,paths in sections(reference):
    if any(p in protected_test_paths or evaluator.is_protected_test_path(p) or evaluator.is_runner_config(p) for p in paths):removed.append({'paths':paths,'reason':'protected evaluation test or runner configuration; not a training edit'});continue
    kept.append(section)
    operations.append({'old_path':paths[0],'new_path':paths[1],'add':'--- /dev/null' in section,'delete':'+++ /dev/null' in section,'rename':'rename from ' in section,'copy':'copy from ' in section,'mode_change':'old mode ' in section,'binary':'GIT binary patch' in section or 'Binary files ' in section})
  except (AssertionError,ValueError) as exception:error=str(exception)
  curated=folder/'production_reference.patch';curated.write_text(''.join(kept));snapshot=pre['task_snapshots'][tid];record={'task_id':tid,'task_split':'DEVELOPMENT','data_role':'ORACLE_REFERENCE_PATCH_SUPERVISION','gold_exposed':True,'genuine_teacher_trajectory':False,'selection_gold_informed':True,'reference_source':'official published tasks.jsonl patch','issue_path':str(issue.relative_to(O)),'issue_sha256':sha(issue),'original_patch_path':str(full.relative_to(O)),'original_patch_sha256':sha(full),'candidate_patch_path':str(curated.relative_to(O)),'candidate_patch_sha256':sha(curated),'candidate_patch_bytes':curated.stat().st_size,'snapshot_path':snapshot['path'],'snapshot_sha256':snapshot['sha256'],'removed_protected_sections':removed,'operations':operations,'staging_error':error,'private_verified':False,'training_eligible':False,'status':'pending_reference_patch_validation' if not error and kept else 'needs_manual_review_or_empty_production_patch'};records.append(record)
 policy={'verified_source':'official competition rules and official starter input description','rules_url':'https://www.kaggle.com/competitions/gemma-4-developer-agent/rules','official_training_description_url':'https://www.kaggle.com/code/ryanholbrook/getting-started-gemma-4-developer-agent/input','scope':'published reference patch field explicitly provided for local training/analysis; do not send private test_patch to solvers','new_user_authorization':'expand bank using public training tasks; no release of protected evaluation tasks','gold_oracle_labels_must_remain_explicit':True,'sft_started':False};(D/'reference_patch_data_policy_v1.json').write_text(json.dumps(policy,indent=2)+'\n');manifest={'bank':'public_reference_patch_bank_v2','created_utc':time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime()),'builder_sha256':sha(Path(__file__)),'source_task_file_sha256':sha(R/'gemma-4-developer-agent/tasks.jsonl'),'policy_sha256':sha(D/'reference_patch_data_policy_v1.json'),'records':records,'distinct_target_tasks':len(records),'dev_tasks':len(split['dev']),'protected_dev_tasks':sorted(protected&set(split['dev'])),'validation_tasks_untouched':len(split['val']),'clean_six_excluded':sorted(clean),'data_role':'ORACLE_REFERENCE_PATCH_SUPERVISION','genuine_teacher_examples':0,'fabricated_tool_workflows':0,'training_eligible':False,'training_started':False,'status':'STAGED_NOT_VALIDATED','max_distinct_local_training_tasks_without_split_changes':len(allowed)};assert {r['task_id'] for r in records}==allowed;(O/'staging_manifest.json').write_text(json.dumps(manifest,indent=2)+'\n');print(json.dumps({'staged_distinct_tasks':len(records),'pending_validation':sum(r['status']=='pending_reference_patch_validation' for r in records),'manual_review':sum(r['status']!='pending_reference_patch_validation' for r in records),'protected_dev':len(protected),'validation_excluded':len(split['val']),'training_started':False},indent=2))
if __name__=='__main__':main()
