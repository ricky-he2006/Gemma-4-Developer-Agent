#!/usr/bin/env python3
"""Evaluator-only exact snapshot/patch pairing, without reconstructing solver history."""
import hashlib,json,os,subprocess,time,uuid
from pathlib import Path
R=Path(__file__).resolve().parents[1];PKG=R/'gemma-4-developer-agent';HERE=R/'local_verify'
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def prepare_wheels(out):
 out=Path(out);out.mkdir();files={}
 for folder in [PKG/'wheels',HERE/'offline_wheels']:
  for p in folder.glob('*.whl'):
   digest=sha(p)
   if p.name in files:assert files[p.name]==digest,'wheel collision';continue
   files[p.name]=digest;os.link(p,out/p.name)
 (out.parent/'wheel_hashes.json').write_text(json.dumps(files,indent=2)+'\n');return out.resolve()
def replay(task_id,patch,snapshot,out,wheels,source):
 patch=Path(patch).resolve();snapshot=Path(snapshot).resolve();out=Path(out).resolve();wheels=Path(wheels).resolve();assert not out.exists();dev=json.loads((HERE/'split.json').read_text());clean=json.loads((R/'gemma4-swe/data/splits/clean_heldout.json').read_text())['tasks'];assert task_id in dev['dev'] and task_id not in clean
 task=next(t for line in (PKG/'tasks.jsonl').read_text().splitlines() if line.strip() for t in [json.loads(line)] if t['instance_id']==task_id);out.mkdir(parents=True);(out/'evaluator').mkdir();taskfile=out/'task.jsonl';taskfile.write_text(json.dumps(task)+'\n');image=subprocess.check_output(['docker','image','inspect','gemma4-sandbox:local','--format','{{.Id}}'],text=True).strip();manifest={'pre_evaluation':True,'task_id':task_id,'base_commit':task['base_commit'],'snapshot_path':str(snapshot),'snapshot_sha256':sha(snapshot),'patch_path':str(patch),'patch_sha256':sha(patch),'source':source,'taskfile_sha256':sha(taskfile),'script_sha256':sha(Path(__file__)),'evaluator_sha256':sha(HERE/'codex_teacher_evaluator.py'),'original_evaluator_sha256':sha(HERE/'in_container.py'),'setup_sha256':sha(PKG/'sandbox/setup.py'),'wheel_hashes_sha256':sha(wheels.parent/'wheel_hashes.json'),'image':image,'resource_limits':{'memory':'4g','memory_swap':'4g','cpus':2,'pids':256},'gold_or_private_tests_given_to_solver':False,'old_solver_snapshot_not_inferred':True};(out/'manifest.pre_run.json').write_text(json.dumps(manifest,indent=2)+'\n');container_name='g4pair_'+uuid.uuid4().hex[:10];cmd=['docker','run','--rm','--init','--memory','4g','--memory-swap','4g','--cpus','2','--pids-limit','256','--name',container_name,'-e','VERIFY_MODE=agent','-v',f'{wheels}:/wheels:ro','-v',f'{taskfile}:/data/tasks.jsonl:ro','-v',f'{PKG/"sandbox/setup.py"}:/sandbox/setup.py:ro','-v',f'{snapshot}:/data/snapshot.tgz:ro','-v',f'{patch}:/data/patch.diff:ro','-v',f'{HERE/"in_container.py"}:/opt/verify/original_evaluator.py:ro','-v',f'{HERE/"codex_teacher_evaluator.py"}:/opt/verify/codex_teacher_evaluator.py:ro','-v',f'{out/"evaluator"}:/out',image,'python3','/opt/verify/codex_teacher_evaluator.py',task_id];start=time.monotonic()
 try:
  proc=subprocess.run(cmd,capture_output=True,text=True,timeout=600)
 except subprocess.TimeoutExpired as error:
  subprocess.run(['docker','rm','-f',container_name],capture_output=True,timeout=30)
  stdout=error.stdout.decode(errors='replace') if isinstance(error.stdout,bytes) else (error.stdout or '')
  stderr=error.stderr.decode(errors='replace') if isinstance(error.stderr,bytes) else (error.stderr or '')
  proc=subprocess.CompletedProcess(cmd,124,stdout,stderr+'\nReplay exceeded 600 seconds; owned container removed.')
 (out/'stdout.log').write_text(proc.stdout);(out/'stderr.log').write_text(proc.stderr);p=out/'evaluator/report.json';report=json.loads(p.read_text()) if p.exists() else {};result={'task_id':task_id,'patch_sha256':sha(patch),'snapshot_sha256':sha(snapshot),'resolved':report.get('resolved') is True,'evaluator_report':report,'docker_exit_code':proc.returncode,'seconds':time.monotonic()-start,'same_evaluation_patch_snapshot_bound':True,'solver_trajectory_training_eligible':False};(out/'result.json').write_text(json.dumps(result,indent=2)+'\n');return result
