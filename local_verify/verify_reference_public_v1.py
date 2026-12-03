"""Recheck a captured teacher patch against existing public tests."""
import hashlib
import json
import subprocess
import uuid
from pathlib import Path
from replay_training_patch_pair_v1 import prepare_wheels
R = Path(__file__).resolve().parents[1]
run = R / 'results/improvement_program_v1/nemotron_reference_grounded_v2_fastapi_14258_20261118T001918Z'
result = json.loads((run / 'attempt_1/attempt.result.json').read_text())
out = R / 'results/improvement_program_v1/reference_teacher_public_recheck_v1'
out.mkdir(exist_ok=False)
wheels = prepare_wheels(out / 'wheels')
task = next(json.loads(line) for line in (R/'gemma-4-developer-agent/tasks.jsonl').read_text().splitlines() if json.loads(line)['instance_id'] == 'fastapi_14258')
public = out/'public_task.json'
public.write_text(json.dumps({k:task[k] for k in ['instance_id','repo','base_commit','problem_statement']}))
patch = Path(result['patch_path'])
assert hashlib.sha256(patch.read_bytes()).hexdigest() == result['patch_sha256']
code = '''import importlib.util,json,subprocess
s=importlib.util.spec_from_file_location('setup','/opt/base.py');m=importlib.util.module_from_spec(s);s.loader.exec_module(m)
t=json.load(open('/data/public_task.json'));m.extract_snapshot(t);m.baseline_commit();m.install_deps(t['repo'])
r=subprocess.run(['git','-C','/workspace','rev-parse','--show-toplevel'],capture_output=True,text=True);assert r.returncode==0 and r.stdout.strip()=='/workspace'
subprocess.run(['git','-C','/workspace','apply','/data/patch.diff'],check=True)
paths=['tests/test_include_router_defaults_overrides.py','tests/test_default_response_class_router.py','tests/test_ws_router.py','tests/test_router_prefix_with_template.py','tests/test_additional_responses_router.py','tests/test_router_events.py','tests/test_empty_router.py','tests/test_router_redirect_slashes.py','tests/test_dependency_overrides.py']
r=subprocess.run(['python3','-m','pytest',*paths,'-x','-q'],cwd='/workspace',capture_output=True,text=True)
json.dump({'exit_code':r.returncode,'stdout':r.stdout,'stderr':r.stderr,'test_paths':paths},open('/out/result.json','w'),indent=2)
raise SystemExit(r.returncode)
'''
cmd=['docker','run','--rm','--network','none','--name','g4public_'+uuid.uuid4().hex[:8]]
for source,target in [(wheels,'/wheels'),(public,'/data/public_task.json'),(R/'gemma-4-developer-agent/snapshots/fastapi_14258.tgz','/data/snapshot.tgz'),(patch,'/data/patch.diff'),(R/'local_verify/in_container.py','/opt/base.py'),(R/'gemma-4-developer-agent/sandbox/setup.py','/sandbox/setup.py')]:cmd+=['-v',f'{source}:{target}:ro']
cmd+=['-v',f'{out}:/out','gemma4-sandbox:local','python3','-c',code]
(out/'manifest.pre_run.json').write_text(json.dumps({'task_id':task['instance_id'],'patch_sha256':result['patch_sha256'],'snapshot_sha256':result['snapshot_sha256'],'private_tests_mounted':False,'script_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest()},indent=2))
r=subprocess.run(cmd,capture_output=True,text=True,timeout=600)
(out/'setup.log').write_text(r.stdout+'\n'+r.stderr)
print('Public recheck exit code',r.returncode)
