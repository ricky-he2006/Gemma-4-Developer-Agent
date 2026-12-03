from pathlib import Path
import shutil,subprocess,json,glob,sys
from adk_submission import validate_directory
R=Path.cwd();name='exp_G002_nemotron_blend';out=R/'experiments'/name;adapter=R/'adapters'/name;dest=R/'submissions'/name
assert (adapter/'adapter_model.safetensors').is_file();assert not dest.exists()
shutil.copytree(R/'submissions/exp_G001_verify_fix',dest,ignore=shutil.ignore_patterns('adapters'))
bundle=dest/'adapters'/name;bundle.mkdir(parents=True)
for f in ['adapter_model.safetensors','adapter_config.json']:shutil.copy2(adapter/f,bundle/f)
for p in (dest/'sub_agents').glob('*.yaml'):p.write_text(p.read_text().replace('adapter: exp_G001_e4b_sft82','adapter: '+name))
validate_directory(dest);print('ADK_VALIDATION=OK',flush=True)
image=json.loads(subprocess.check_output(['docker','inspect','vllm-e4b-m001-m002']))[0]['Config']['Image'];container='vllm-e4b-g002-nemotron'
cmd=['docker','run','-d','--name',container,'--gpus','all','--ipc','host','-p','8012:8000','-v',str(R/'models/gemma-4-E4B-it-qat-w4a16-ct')+':/model:ro','-v',str(adapter)+':/adapters/g002:ro',image,'/model','--served-model-name','gemma-4-e4b-it-qat-w4a16-ct','--host','0.0.0.0','--port','8000','--gpu-memory-utilization','0.35','--max-model-len','32768','--dtype','bfloat16','--tensor-parallel-size','1','--enable-auto-tool-choice','--tool-call-parser','gemma4','--reasoning-parser','gemma4','--enable-lora','--lora-modules',name+'=/adapters/g002','--max-lora-rank','128']
subprocess.run(cmd,check=True)
p=subprocess.Popen(['docker','logs','-f',container],stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True)
for line in p.stdout:
 if 'Engine core initialization failed' in line:raise RuntimeError(line)
 if 'Application startup complete' in line:break
p.terminate()
script=(R/'experiments/exp_G001_verify_fix/run_val32.py').read_text().replace("out=R/'experiments/exp_G001_verify_fix'","out=R/'experiments/exp_G002_nemotron_blend'").replace('exp_G001_verify_fix',name).replace("'8010'","'8012'").replace('vllm-e4b-m001-m002',container).replace('G001_verify_fix','G002_nemotron_blend')
script=script.replace('experiments/exp_G002_nemotron_blend/panel_runner.py','experiments/exp_G001_verify_fix/panel_runner.py')
(out/'run_val32.py').write_text(script)
subprocess.run([str(R/'.venv/bin/python'),str(out/'run_val32.py')],check=True)
