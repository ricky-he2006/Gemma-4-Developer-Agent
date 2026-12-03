from pathlib import Path
import json,subprocess,dataclasses
from adk_submission import VllmConfig,VllmServer,discover_adapters
R=Path.cwd();O=R/'experiments/exp_G002_rft_v2_gate';bundle=O/'serving_bundle';adapters=discover_adapters(bundle)
cfg=VllmConfig(model='/model',port=8000,host='0.0.0.0',tool_call_parser='gemma4',reasoning_parser='gemma4',max_model_len=32768,dtype='bfloat16',gpu_memory_utilization=.40,enable_auto_tool_choice=True,enable_lora=True,max_loras=8,max_lora_rank=128,tensor_parallel_size=1,scheduler_reserve_full_isl=True,extra_args=['--served-model-name','gemma-4-e4b-it-qat-w4a16-ct','--logprobs-mode','raw_logits','--max-logprobs','256'])
server=VllmServer(cfg,adapter_manifest=adapters);cmd=server.build_cmd();cmd=[s.replace(str(bundle),'/bundle') for s in cmd[1:]]
(O/'serving_command.json').write_text(json.dumps({'command':['python3',*cmd],'adapter_names':list(adapters.adapters),'checkpoint_directory_paths':True,'generated_by':'adk_submission.VllmServer.build_cmd','target_stack_parity':False},indent=2))
image=json.loads(subprocess.check_output(['docker','inspect','vllm-e4b-g002-rft']))[0]['Config']['Image'];name='vllm-e4b-rft-safety-gate'
subprocess.run(['docker','run','-d','--name',name,'--gpus','all','--ipc','host','-p','8010:8000','-v',str(R/'models/gemma-4-E4B-it-qat-w4a16-ct')+':/model:ro','-v',str(bundle)+':/bundle:ro','--entrypoint','python3',image,*cmd],check=True)
p=subprocess.Popen(['docker','logs','-f',name],stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True)
for line in p.stdout:
 if 'Engine core initialization failed' in line or 'unrecognized arguments:' in line:raise RuntimeError(line)
 if 'Application startup complete' in line:break
p.terminate();print('SAFETY_GATE_SERVER_READY',flush=True)
