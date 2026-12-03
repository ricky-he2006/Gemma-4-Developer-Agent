#!/usr/bin/env python3
"""Real competition-tool execution of known reference fixes; explicitly oracle-guided.

No model or blind teacher is called. No hidden test/reference file is mounted
into the tool sandbox. Public test outputs and native submit capture are real.
Oracle localization is context-only, not a claimed learned search decision.
"""
import ast,hashlib,importlib.util,json,re,shlex,subprocess,sys,tempfile,threading,time,uuid
from pathlib import Path
from types import SimpleNamespace
R=Path(__file__).resolve().parents[2];D=R/'gemma4-swe/data/improvement_program_v1';BANK=D/'public_reference_patch_bank_v3';J=R/'results/improvement_program_v1/reference_agent_loop_expansion_v1';sys.path.insert(0,str(R/'gemma4-swe/scripts'));sys.path.insert(0,str(R/'local_verify'))
from sanitize_sft_tool_schema import process_record
from replay_training_patch_pair_v1 import prepare_wheels,replay,sha
from swegemma.tools import create_tools

class DockerIO:
 def exec(self,container,command,timeout=120):
  try:
   p=subprocess.run(['docker','exec','-w','/workspace',container,'/bin/bash','-c',command],capture_output=True,text=True,timeout=timeout);return SimpleNamespace(exit_code=p.returncode,stdout=p.stdout,stderr=p.stderr,timed_out=False)
  except subprocess.TimeoutExpired:return SimpleNamespace(exit_code=124,stdout='',stderr='real command timeout',timed_out=True)
 def copy_from(self,container,source,dest):subprocess.run(['docker','cp',f'{container}:{source}',str(dest)],capture_output=True,check=True)
 def copy_to(self,container,source,dest):subprocess.run(['docker','cp',str(source),f'{container}:{dest}'],capture_output=True,check=True)
class ReplayContext:
 def __init__(self,container,repo):
  self.container_id=container;self.repo=repo;self.task=SimpleNamespace(repo=repo,test_files=[]);self.docker=DockerIO();self.harness=SimpleNamespace(command_timeout_seconds=120,max_stdout_chars=5000,max_file_lines=150,max_file_chars=10000);self.budget=SimpleNamespace(time_minutes=4.5,tool_calls=60,turns=100);self.tool_calls_used=0;self.patch_submitted=False;self.submitted_patch=None;self.tool_lock=threading.Lock();self.start=time.monotonic()
 @property
 def agent_elapsed_seconds(self):return time.monotonic()-self.start
 @property
 def remaining_time_seconds(self):return max(0,270-self.agent_elapsed_seconds)
 def check_budget(self,count_tool_call=True):
  if self.remaining_time_seconds<=0 or (count_tool_call and self.tool_calls_used>=60):return json.dumps({'status':'error','error_type':'BudgetExceeded','error_message':'actual replay budget exhausted'})
  if count_tool_call:self.tool_calls_used+=1
  return None
 def assert_exact_root(self):
  result=self.docker.exec(self.container_id,'test -d /workspace/.git && git -C /workspace rev-parse --show-toplevel');assert result.exit_code==0 and result.stdout.strip()=='/workspace','Git root is not exact task-local /workspace'

def execute_task(tid,wheels,stage,validated,guide):
 out=J/'runs'/f'{tid}_{uuid.uuid4().hex[:8]}';out.mkdir(parents=True);entry=next(r for r in stage['records'] if r['task_id']==tid);assert tid not in stage['protected_dev_tasks'];snapshot=R/entry['snapshot_path'];assert sha(snapshot)==entry['snapshot_sha256'];issue=json.loads((BANK/entry['issue_path']).read_text());components=[r for r in validated['records'] if r['task_id']==tid];task_validation=next(r for r in validated['tasks'] if r['task_id']==tid);assert components and task_validation['reference_private_verified'] and task_validation['training_examples_ready'];records=[json.loads((BANK/r['path']).read_text()) for r in components];image=subprocess.check_output(['docker','image','inspect','gemma4-sandbox:local','--format','{{.Id}}'],text=True).strip();name='g4refloop_'+uuid.uuid4().hex[:10];public=out/'public_task.json';public.write_text(json.dumps({'instance_id':tid,'repo':issue['repo'],'base_commit':issue['base_commit'],'problem_statement':issue['problem_statement']})+'\n');manifest={'pre_run':True,'run_id':out.name,'task_id':tid,'task_split':'DEVELOPMENT','data_role':'ORACLE_REFERENCE_GUIDED_TOOL_REPLAY','gold_exposed_at_curation':True,'blind_teacher_solve':False,'model_checkpoint':None,'no_model_called':True,'snapshot_sha256':sha(snapshot),'original_reference_sha256':entry['original_patch_sha256'],'curated_reference_sha256':entry['candidate_patch_sha256'],'script_sha256':sha(Path(__file__)),'tool_guide_sha256':sha(guide),'native_tool_sources':{p.name:sha(p) for p in (R/'.venv/lib/python3.12/site-packages/swegemma/tools').glob('*.py')},'image':image,'private_test_or_reference_files_mounted':False,'budget':{'seconds':270,'tools':60,'command_seconds':120}};(out/'manifest.pre_run.json').write_text(json.dumps(manifest,indent=2)+'\n');subprocess.run(['docker','run','-d','--network','none','--name',name,'-v',f'{snapshot}:/data/snapshot.tgz:ro','-v',f'{public}:/data/public_task.json:ro','-v',f'{R/"local_verify/in_container.py"}:/opt/verify/base_setup.py:ro','-v',f'{R/"gemma-4-developer-agent/sandbox/setup.py"}:/sandbox/setup.py:ro','-v',f'{wheels}:/wheels:ro',image,'sleep','1800'],capture_output=True,check=True)
 messages=[{'role':'system','content':'You are a software-repair agent in /workspace. Work offline. Use actual tool evidence to inspect code, make the change, verify it, and submit.\n\n'+guide.read_text()},{'role':'user','content':issue['problem_statement']}];events=[];result={'task_id':tid,'run_id':out.name,'data_role':manifest['data_role'],'training_eligible':False,'private_resolved':False}
 try:
  setup="import importlib.util,json,subprocess; s=importlib.util.spec_from_file_location('base_setup','/opt/verify/base_setup.py'); m=importlib.util.module_from_spec(s);s.loader.exec_module(m); t=json.load(open('/data/public_task.json'));m.extract_snapshot(t);m.baseline_commit();m.install_deps(t['repo']);subprocess.run(['git','-C','/workspace','add','-A'],check=True);subprocess.run(['git','-C','/workspace','commit','--allow-empty','-qm','guided_replay_base'],check=True);subprocess.run(['git','-C','/workspace','tag','-f','_swegemma_baseline'],check=True)";p=subprocess.run(['docker','exec',name,'python3','-c',setup],capture_output=True,text=True,timeout=1800);(out/'setup.log').write_text(p.stdout+'\n'+p.stderr);assert p.returncode==0,'sandbox setup failed';ctx=ReplayContext(name,issue['repo']);ctx.assert_exact_root();tools=create_tools(ctx)
  fingerprint="import hashlib,json,os,pathlib,subprocess; root=pathlib.Path('/workspace');paths=subprocess.check_output(['git','-C',str(root),'ls-files','-z']).decode().split(chr(0)); rows=[]\nfor rel in sorted(p for p in paths if p):\n p=root/rel\n if p.is_symlink():rows.append((rel,'symlink',os.readlink(p)))\n elif p.is_file():rows.append((rel,p.stat().st_mode&511,hashlib.sha256(p.read_bytes()).hexdigest()))\nprint(json.dumps({'files':len(rows),'sha256':hashlib.sha256(json.dumps(rows,separators=(',',':')).encode()).hexdigest()}))";fp=ctx.docker.exec(name,'python3 -c '+shlex.quote(fingerprint));assert fp.exit_code==0;(out/'before_agent_snapshot_fingerprint.json').write_text(fp.stdout)
  def call(tool,args,phase,loss=True):
   ctx.assert_exact_root();cid=f'call_{len(events)}';message={'role':'assistant','content':'','loss':loss,'tool_calls':[{'id':cid,'type':'function','function':{'name':tool,'arguments':args}}]};_,errors,_=process_record({'messages':[message]},normalize=False);assert not errors,errors;start=time.monotonic();observation=tools[tool](**args);event={'tool':tool,'arguments':args,'phase':phase,'loss':loss,'observation':observation,'latency_s':time.monotonic()-start,'elapsed_s':ctx.agent_elapsed_seconds};events.append(event);messages.extend([message,{'role':'tool','name':tool,'tool_call_id':cid,'content':json.dumps(observation,ensure_ascii=False)}]);(out/'trajectory.json').write_text(json.dumps({'task_id':tid,'messages':messages,'events':events},indent=2)+'\n');return observation
  call('get_status',{},'budget')
  files=sorted(task_validation['exact_final_file_states']);find='find . -type f \\( '+' -o '.join('-path '+shlex.quote('./'+p) for p in files)+' \\)';located=call('run_command',{'command':find},'reference_supplied_localization',loss=False);assert located['status']=='ok'
  for record in records:
   action=record['messages'][-1]['tool_calls'][0]['function'];assert action['name']=='edit_file','pilot supports existing-file edits only';a=action['arguments'];assert a['filepath'] in located.get('stdout',''),'target path not shown in actual localization output';readcode='import pathlib,json;print(json.dumps(pathlib.Path('+repr('/workspace/'+a['filepath'])+').read_text()))';current=ctx.docker.exec(name,'python3 -c '+shlex.quote(readcode));assert current.exit_code==0;source=json.loads(current.stdout);assert source.count(a['old_string'])==1;line=source[:source.index(a['old_string'])].count('\n')+1;span=a['old_string'].count('\n')+1;assert span<=145;obs=call('read_file',{'filepath':a['filepath'],'start_line':max(1,line-2),'end_line':line+span+2},'inspect_implementation');assert obs['status']=='ok' and a['old_string'].rstrip('\n') in obs['content'];edited=call('edit_file',a,'reference_guided_edit');assert edited['status']=='ok',edited
  syntax='import ast,pathlib; '+ '; '.join('ast.parse(pathlib.Path('+repr('/workspace/'+p)+').read_text())' for p in files if p.endswith('.py'));syntax_result=call('run_command',{'command':'python3 -c '+shlex.quote(syntax)},'syntax_check');assert syntax_result['status']=='ok'
  listed=call('run_command',{'command':"find tests -type f -name 'test*.py' | sort"},'discover_public_tests');assert listed['status']=='ok';paths=[p for p in listed.get('stdout','').splitlines() if p.endswith('.py')];tokens=set(re.findall('[a-z]{3,}',issue['problem_statement'].lower()))-{'the','and','for','with','this','that','when','using','from','fix','bug','are','not','can','does','should','would','https','github','com'};tokens|={Path(p).stem.lstrip('_') for p in files};score=lambda p:sum(word in Path(p).stem.lower() for word in tokens);paths=sorted(paths,key=lambda p:(-score(p),len(p),p));assert paths and score(paths[0])>0,'no relevant existing public test found';testpath=paths[0];call('read_file',{'filepath':testpath,'start_line':1,'end_line':60},'inspect_public_test');tested=call('run_command',{'command':'python3 -m pytest '+shlex.quote(testpath)+" -x -q -o addopts=''"},'run_public_test');public_pass=tested.get('status')=='ok' and bool(re.search(r'\b[1-9][0-9]* passed\b',tested.get('stdout','')))
  call('get_status',{},'budget');submitted=call('submit_patch',{},'submit');assert submitted['status']=='ok' and ctx.submitted_patch;patch=out/'final.patch';patch.write_text(ctx.submitted_patch);ctx.assert_exact_root();(out/'patch_capture.json').write_text(json.dumps({'task_id':tid,'run_id':out.name,'snapshot_fingerprint':json.loads(fp.stdout),'snapshot_archive_sha256':sha(snapshot),'patch_sha256':sha(patch),'captured_before_sandbox_teardown':True,'git_root':'/workspace','outer_git_used':False,'schema_valid':True,'public_test_pass':public_pass,'public_test_path':testpath,'tool_count':ctx.tool_calls_used,'agent_elapsed_s':ctx.agent_elapsed_seconds},indent=2)+'\n');result.update(patch_path=str(patch.relative_to(R)),patch_sha256=sha(patch),public_test_pass=public_pass,tool_count=ctx.tool_calls_used,sandbox_git_root_proven=True,localization_supplied=True,oracle_search_loss_masked=True,reference_edits_executed=True)
 finally:subprocess.run(['docker','rm','-f',name],capture_output=True)
 if result.get('patch_path'):
  ev=replay(tid,R/result['patch_path'],snapshot,out/'private_replay',wheels,{'data_role':manifest['data_role'],'run_id':out.name,'trajectory_sha256':sha(out/'trajectory.json'),'captured_before_teardown':True,'public_test_selection':'actual public test filenames scored from issue words and implementation basename; no private test paths'});actual=out/'private_replay/evaluator/agent_patch.diff';assert actual.exists() and sha(actual)==result['patch_sha256'],'evaluator patch differs from captured submission';result['private_resolved']=ev['resolved'];result['training_eligible']=bool(ev['resolved'] and result['public_test_pass']);result['native_tool_loop_complete']=True;result['independent_teacher_solve']=False
 (out/'result.json').write_text(json.dumps(result,indent=2)+'\n');return result

def main():
 deadline=time.monotonic()+7200
 while time.monotonic()<deadline:
  status_path=R/'results/improvement_program_v1/e4b_tool_knowledge_ablation_v1/status.json'
  status=json.loads(status_path.read_text())
  if status['stage'] in ['complete','STOPPED']:break
  time.sleep(15)
 else:raise RuntimeError('tool-guide comparison still running; reference expansion deferred')
 J.mkdir(exist_ok=False);wheels=prepare_wheels(J/'wheels');stage=json.loads((BANK/'staging_manifest.json').read_text());validated=json.loads((BANK/'validation_manifest.json').read_text());guide=D/'agent_tool_knowledge_v1.md';assert guide.exists();targets=['fastapi_15589','fastapi_15023','requests_7505','requests_7427','requests_7309','requests_7205','rich_4076','fastapi_14258','fastapi_13920','fastapi_14786','fastapi_14479','fastapi_12942'];(J/'manifest.pre_run.json').write_text(json.dumps({'script_sha256':sha(Path(__file__)),'task_ids':targets,'source_validation_sha256':sha(BANK/'validation_manifest.json'),'data_role':'ORACLE_REFERENCE_GUIDED_TOOL_REPLAY','gold_given_to_solving_teacher':False,'no_model_called':True,'complete_hidden_or_reference_files_in_sandbox':False,'training_started':False},indent=2));rows=[]
 for tid in targets:
  try:row=execute_task(tid,wheels,stage,validated,guide)
  except Exception as error:row={'task_id':tid,'training_eligible':False,'error':repr(error),'data_role':'ORACLE_REFERENCE_GUIDED_TOOL_REPLAY'}
  rows.append(row);(D/'reference_agent_loop_expansion_v1_result.json').write_text(json.dumps({'rows':rows,'complete':len(rows)==len(targets),'genuine_teacher_count':0,'training_started':False},indent=2)+'\n');print(json.dumps(row),flush=True)
if __name__=='__main__':main()
