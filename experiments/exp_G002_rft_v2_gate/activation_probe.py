from pathlib import Path
import json,time,urllib.request
O=Path.cwd()/'experiments/exp_G002_rft_v2_gate';base='gemma-4-e4b-it-qat-w4a16-ct';url='http://127.0.0.1:8010/v1/completions'
def logits(model,prompt):
 payload={'model':model,'prompt':prompt,'temperature':0,'seed':314159,'max_tokens':1,'logprobs':128,'return_tokens_as_token_ids':True}
 req=urllib.request.Request(url,data=json.dumps(payload).encode(),headers={'Content-Type':'application/json','Authorization':'Bearer EMPTY'})
 start=time.monotonic()
 with urllib.request.urlopen(req,timeout=60) as r:d=json.load(r)
 return d['choices'][0]['logprobs']['top_logprobs'][0],round(time.monotonic()-start,3)
def difference(a,b):
 common=set(a)&set(b);assert common;return max(abs(a[t]-b[t]) for t in common),len(common)
probes=['def add(a, b):\n    return','A Python unit test fails with AssertionError. The smallest correct fix is','class Cache:\n    def get(self, key):\n        '];rows=[]
for prompt in probes:
 a,t1=logits(base,prompt);again,t2=logits(base,prompt);noise,_=difference(a,again)
 for adapter in ['exp_G002_rft_v2','e4b_onpolicy_v2']:
  b,t3=logits(adapter,prompt);delta,n=difference(a,b);rows.append({'adapter':adapter,'raw_logit_max_abs_delta_on_common_top_tokens':delta,'tokens_compared':n,'base_repeat_noise':noise,'active_above_repeat_noise':delta>noise+1e-6,'latency_seconds':t3})
report={'mode':'raw_logits via vLLM --logprobs-mode raw_logits (not normalized log probabilities)','mount_method':'adk_submission.discover_adapters + VllmServer.build_cmd, PEFT checkpoint directories','local_vllm':'0.29.1rc1.dev452+g3df4ae153','target_vllm':'0.19.1','google_adk':'1.36.1','local_tensor_parallel_size':1,'target_tensor_parallel_size':4,'exact_Kaggle_stack_certified':False,'rows':rows,'RFT_activation_passed':any(r['active_above_repeat_noise'] for r in rows if r['adapter']=='exp_G002_rft_v2'),'onpolicy_activation_passed':any(r['active_above_repeat_noise'] for r in rows if r['adapter']=='e4b_onpolicy_v2')}
(O/'activation_report.json').write_text(json.dumps(report,indent=2));print(json.dumps(report),flush=True);assert report['RFT_activation_passed'] and report['onpolicy_activation_passed']
