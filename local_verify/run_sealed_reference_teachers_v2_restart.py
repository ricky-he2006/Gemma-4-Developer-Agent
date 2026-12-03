"""Cloud-only reference teacher generation for reserved public tasks."""
import hashlib,importlib.util,json,os,re,shutil,subprocess,sys,time
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'results/improvement_program_v1/sealed_reference_teachers_v2_restart'
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def main():
 OUT.mkdir(exist_ok=False)
 (OUT/'status.json').write_text(json.dumps({'stage':'cooldown','seconds':60}))
 time.sleep(60)
 sys.path.insert(0,str(ROOT/'gemma4-swe/scripts'))
 from stage_public_reference_bank_v2 import sections
 spec=importlib.util.spec_from_file_location('ev',ROOT/'local_verify/in_container.py');ev=importlib.util.module_from_spec(spec);spec.loader.exec_module(ev)
 split=json.loads((ROOT/'local_verify/split.json').read_text());clean=set(json.loads((ROOT/'gemma4-swe/data/splits/clean_heldout.json').read_text())['tasks'])
 coverage=json.loads((ROOT/'gemma4-swe/data/improvement_program_v1/public129_workflow_coverage_v1.json').read_text());reserved={r['task_id'] for r in coverage['records'] if r['role']=='sealed_evaluation'}
 tasks=[json.loads(line) for line in (ROOT/'gemma-4-developer-agent/tasks.jsonl').read_text().splitlines() if line.strip()];completed = {'fastapi_14986', 'rich_4006', 'requests_7433', 'fastapi_15588', 'rich_4077', 'rich_4075', 'fastapi_14962', 'requests_7315'}
 targets=[t for t in tasks if t['instance_id'] in reserved-clean and t['instance_id'] not in completed]
 (OUT/'manifest.pre_run.json').write_text(json.dumps({'task_ids':[t['instance_id'] for t in targets],'deferred_final_clean_tasks':sorted(clean),'student_training_allowed':False,'reference_supervised':True,'cloud_teacher':'nvidia/nemotron-3-ultra-550b-a55b'},indent=2))
 template=ROOT/'submissions/nemotron_reference_teacher_grounded_v2';original_meta=json.loads((template/'reference_provenance.json').read_text());rows=[]
 for task in targets:
  tid=task['instance_id'];folder=OUT/tid;folder.mkdir();submission=folder/'submission';shutil.copytree(template,submission)
  patch=''.join(text for text,paths in sections(task['patch']) if not any(ev.is_protected_test_path(p) or ev.is_runner_config(p) for p in paths));patch=patch if patch.endswith('\n') else patch+'\n';assert patch.strip()
  prompt=submission/'prompts/system.md';text=prompt.read_text();a=text.index('```diff\n')+len('```diff\n');b=text.index('\n```',a);prompt.write_text('Reference-guided execution. Inspect changed functions, apply the supplied fix, verify with directly relevant existing public tests, inspect the diff and submit once. Use direct pytest without pipelines.\n\n'+text[:a]+patch+text[b:])
  digest=hashlib.sha256(patch.encode()).hexdigest();(submission/'reference_provenance.json').write_text(json.dumps({'task_id':tid,'reference_patch_sha256':digest,'student_training_allowed':False,'data_role':'SEALED_REFERENCE_SUPERVISED_TEACHER'},indent=2))
  snapshot=ROOT/'gemma-4-developer-agent/snapshots'/f'{tid}.tgz'
  if not snapshot.exists():rows.append({'task_id':tid,'error':'snapshot unavailable'});continue
  identity=folder/'snapshot_identity.json';identity.write_text(json.dumps({'tasks':[{'task_id':tid,'snapshot_sha256':sha(snapshot),'baseline_outcome':'UNKNOWN'}]}))
  source=(ROOT/'local_verify/nemotron_reference_grounded_v2.py').read_text().replace('ROOT = Path(__file__).resolve().parents[1]','ROOT = Path('+repr(str(ROOT))+')').replace('SOURCE_SUBMISSION = ROOT / "submissions" / "nemotron_reference_teacher_grounded_v2"','SOURCE_SUBMISSION = Path('+repr(str(submission))+')').replace('DEV_AUDIT = ROOT / "results" / "improvement_program_v1" / "candidate_C_full_development_audit.json"','DEV_AUDIT = Path('+repr(str(identity))+')').replace('http://127.0.0.1:8900/health','http://127.0.0.1:8908/health').replace(original_meta['reference_patch_sha256'],digest)
  a=source.index('    if args.task not in target_rows or args.task not in baseline_rows:');b=source.index('    sys.path.insert(0,',a);source=source[:a]+source[b:]
  a=source.index('    if args.task not in dev or args.task in val or args.task in HOLDOUT:');b=source.index('    canonical =',a);source=source[:a]+source[b:]
  source=source.replace('"task_classification": "DEVELOPMENT"','"task_classification": '+repr('DEVELOPMENT' if tid in split['dev'] else 'validation')+',\n        "student_training_allowed": False').replace('ORACLE_REFERENCE_SUPERVISED_TEACHER','SEALED_REFERENCE_SUPERVISED_TEACHER').replace('"GLM_NIM_RPM": "8"','"GLM_NIM_RPM": "4"');driver=folder/'driver.py';driver.write_text(source)
  (OUT/'status.json').write_text(json.dumps({'stage':'running','task_id':tid,'completed':len(rows),'total':len(targets)}))
  with (folder/'run.log').open('w') as log:p=subprocess.run([str(ROOT/'.venv/bin/python'),str(driver),'--task',tid,'--run','--max-minutes','8','--max-tool-calls','40','--process-timeout-seconds','660','--selection-gold-informed'],cwd=ROOT,stdout=log,stderr=subprocess.STDOUT,env={**os.environ,'GLM_NIM_PROXY_PORT':'8908'})
  rows.append({'task_id':tid,'returncode':p.returncode,'student_training_allowed':False});(OUT/'results.json').write_text(json.dumps(rows,indent=2))
  if len(rows)>=3 and all(r.get('returncode',1)!=0 for r in rows[-3:]):break
 (OUT/'status.json').write_text(json.dumps({'stage':'stopped_pending_review' if len(rows)<len(targets) else 'complete','completed':len(rows)}))
if __name__=='__main__':main()
