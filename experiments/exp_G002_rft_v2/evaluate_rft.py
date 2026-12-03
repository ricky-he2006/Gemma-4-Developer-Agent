from pathlib import Path
import shutil,subprocess,json,glob,sys,yaml,hashlib
from adk_submission import validate_directory
R=Path.cwd();name='exp_G002_rft_v2';out=R/'experiments'/name;adapter=R/'adapters'/name;dest=R/'submissions'/name;source=R/'submissions/exp_G001_sft82'
assert (adapter/'adapter_model.safetensors').is_file();assert not dest.exists()
shutil.copytree(source,dest,ignore=shutil.ignore_patterns('adapters'))
bundle=dest/'adapters'/name;bundle.mkdir(parents=True)
for f in ['adapter_model.safetensors','adapter_config.json']:shutil.copy2(adapter/f,bundle/f)
for p in (dest/'sub_agents').glob('*.yaml'):
 p.write_text(p.read_text().replace('adapter: exp_G001_e4b_sft82','adapter: '+name))
 assert yaml.safe_load(p.read_text())['tools']==yaml.safe_load((source/'sub_agents'/p.name).read_text())['tools']
for p in (dest/'configs').glob('sampling*.yaml'):
 d=yaml.safe_load(p.read_text());d['temperature']=0.0;d['top_p']=0.95;p.write_text(yaml.safe_dump(d,sort_keys=False))
assert all(p.read_bytes()==(source/'prompts'/p.name).read_bytes() for p in (dest/'prompts').glob('*.md'))
validate_directory(dest);print('ADK_VALIDATION=OK PROMPTS_AND_TOOL_DEFINITIONS_UNCHANGED=YES EVAL_TEMPERATURE=0.0',flush=True)
image=json.loads(subprocess.check_output(['docker','inspect','vllm-e4b-g001-pass8']))[0]['Config']['Image'];container='vllm-e4b-g002-rft'
cmd=['docker','run','-d','--name',container,'--gpus','all','--ipc','host','-p','8010:8000','-v',str(R/'models/gemma-4-E4B-it-qat-w4a16-ct')+':/model:ro','-v',str(adapter)+':/adapters/swe_lora:ro',image,'/model','--served-model-name','gemma-4-e4b-it-qat-w4a16-ct','--host','0.0.0.0','--port','8000','--gpu-memory-utilization','0.40','--max-model-len','32768','--dtype','bfloat16','--tensor-parallel-size','1','--enable-auto-tool-choice','--tool-call-parser','gemma4','--reasoning-parser','gemma4','--enable-lora','--lora-modules',name+'=/adapters/swe_lora','--max-lora-rank','128']
subprocess.run(cmd,check=True)
p=subprocess.Popen(['docker','logs','-f',container],stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True)
for line in p.stdout:
 if 'Engine core initialization failed' in line:raise RuntimeError(line)
 if 'Application startup complete' in line:break
p.terminate()
refs=sorted(glob.glob('results/improvement_program_v1/candidate_exp_G001_sft82_val32_c*/manifest.pre_run.json'));panels=[json.load(open(f))['task_ids'] for f in refs];assert len(panels)==3 and len(set(sum(panels,[])))==32
ps=[]
for i,ids in enumerate(panels):
 command=[str(R/'.venv/bin/python'),'-c',"import runpy,sys; d=runpy.run_path('gemma4-swe/scripts/run_provenanced_panel.py'); d['main'].__globals__['DEV'].update(sys.argv[sys.argv.index('--task-ids')+1:]); d['main']()",'--candidate',f'{name}_val32_c{i}','--adapter','adapters/'+name,'--base-model','gemma-4-e4b-it-qat-w4a16-ct','--model-path','models/gemma-4-E4B-it-qat-w4a16-ct','--submission-dir','submissions/'+name,'--server-port','8010','--container-name',container,'--selection-basis','same_G001_val32_panel_temp0_untouched_prompt','--execute','--task-ids',*ids]
 ps.append(subprocess.Popen(command,stdout=open(out/f'val32_c{i}.log','w'),stderr=subprocess.STDOUT))
codes=[p.wait() for p in ps];print('VAL32_EXIT_CODES',codes,flush=True)
dirs=sorted(glob.glob('results/improvement_program_v1/candidate_'+name+'_val32_c*'))
for i,d in enumerate(dirs):(out/f'val32_c{i}').symlink_to((R/d).resolve(),target_is_directory=True)
r=subprocess.run([str(R/'.venv/bin/python'),'experiments/eval_helper.py','G001_rft_v2',*dirs],capture_output=True,text=True);(out/'score.txt').write_text(r.stdout+r.stderr);print(r.stdout,flush=True)
subprocess.run(['docker','stop',container],check=True)
for path,h in json.loads((out/'protected_fingerprints.json').read_text()).items():
 with (R/path).open('rb') as f:assert hashlib.file_digest(f,'sha256').hexdigest()==h,path
print('PROTECTED_ARTIFACTS_UNCHANGED=YES',flush=True);sys.exit(int(any(codes) or r.returncode))
