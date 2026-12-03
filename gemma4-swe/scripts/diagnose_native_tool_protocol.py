#!/usr/bin/env python3
"""Synthetic, nonexecuting native-vs-OpenAI tool protocol diagnostics."""
import hashlib,json,time,urllib.request,uuid
from pathlib import Path
from transformers import AutoTokenizer
R=Path(__file__).resolve().parents[2]
out=R/'results/improvement_program_v1'/('native_tool_protocol_'+time.strftime('%Y%m%dT%H%M%SZ',time.gmtime())+'_'+uuid.uuid4().hex[:6])
out.mkdir()
def sha(p): return hashlib.sha256(p.read_bytes()).hexdigest()
tok=AutoTokenizer.from_pretrained(R/'models/gemma-4-31B-it-qat-w4a16-ct',local_files_only=True)
schema={'type':'function','function':{'name':'edit_file','description':'Replace exact existing text. Provide three separate string fields.','parameters':{'type':'object','properties':{k:{'type':'string'} for k in ['filepath','old_string','new_string']},'required':['filepath','old_string','new_string']}}}
cases=[{'name':'plain','args':{'filepath':'pkg/demo.py','old_string':'answer = 1','new_string':'answer = 2'}},{'name':'python_quotes','args':{'filepath':'pkg/demo.py','old_string':'def f(x: "Text"):\n    return {"key": x}\n','new_string':'def f(x: "Text"):\n    return {"key": str(x)}\n'}},{'name':'punctuation_unicode','args':{'filepath':'pkg/demo.py','old_string':'value = "你好 `a,b:c` {x}"\n','new_string':'value = "你好 `a,b:c` {y}"\n'}}]
manifest={'experiment_id':out.name,'created_utc':time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime()),'purpose':'synthetic exact argument copying; no task data; no tools executed','models':['gemma-4-31b-it-qat-w4a16-ct','swe_lora'],'adapter_sha256':sha(R/'results/improvement_program_v1/checkpoints/candidate_C_committed_ea90_pointer/adapter_model.safetensors'),'script_sha256':sha(Path(__file__)),'template_sha256':sha(R/'models/gemma-4-31B-it-qat-w4a16-ct/chat_template.jinja'),'tools':[schema],'cases':cases,'sampling':{'temperature':0,'seed':0,'max_tokens':512},'comparison_limit':'raw and chat are separate deterministic requests; do not infer parser causality unless raw generation matches','pre_run':True}
(out/'manifest.pre_run.json').write_text(json.dumps(manifest,indent=2,ensure_ascii=False))
print(out,flush=True)
def request(endpoint,body):
 start=time.time()
 req=urllib.request.Request('http://127.0.0.1:8000/v1/'+endpoint,data=json.dumps(body).encode(),headers={'Content-Type':'application/json'})
 with urllib.request.urlopen(req,timeout=90) as f: data=json.load(f)
 return {'latency_seconds':time.time()-start,'response':data}
rows=[]
for model in manifest['models']:
 for case in cases:
  messages=[{'role':'system','content':'Call edit_file exactly once with the user-provided arguments. Copy all strings exactly. No explanation.'},{'role':'user','content':json.dumps(case['args'],ensure_ascii=False)}]
  prompt=tok.apply_chat_template(messages,tools=[schema],tokenize=False,add_generation_prompt=True,enable_thinking=False)
  row={'model':model,'case':case['name'],'expected':case['args'],'rendered_prompt':prompt}
  for endpoint in ['completions','chat/completions']:
   body={'model':model,'temperature':0,'seed':0,'max_tokens':512}
   if endpoint=='completions':body.update(prompt=prompt,skip_special_tokens=False)
   else:body.update(messages=messages,tools=[schema],chat_template_kwargs={'enable_thinking':False})
   try:
    result=request(endpoint,body);row[endpoint]=result
    if endpoint=='chat/completions':
     calls=result['response']['choices'][0]['message'].get('tool_calls',[])
     row['parsed_exact_match']=len(calls)==1 and calls[0]['function']['name']=='edit_file' and json.loads(calls[0]['function']['arguments'])==case['args']
   except Exception as e:row[endpoint]={'error':str(e)}
   (out/(model.replace('/','_')+'_'+case['name']+'.json')).write_text(json.dumps(row,indent=2,ensure_ascii=False))
  rows.append(row)
  print(model,case['name'],'parsed_exact_match',row.get('parsed_exact_match'),flush=True)
(out/'report.json').write_text(json.dumps({'manifest_sha256':sha(out/'manifest.pre_run.json'),'rows':rows},indent=2,ensure_ascii=False))
