#!/usr/bin/env python3
"""Exact installed native argument parser and synthetic source-block probes."""
import ast,hashlib,importlib.util,json,logging,re,subprocess,time,urllib.request,uuid
from pathlib import Path
from transformers import AutoTokenizer
R=Path(__file__).resolve().parents[2]
O=R/'results/improvement_program_v1'/('protocol_training_v2_'+time.strftime('%Y%m%dT%H%M%SZ',time.gmtime())+'_'+uuid.uuid4().hex[:6]);O.mkdir()
def sha(b):return hashlib.sha256(b).hexdigest()
source=subprocess.check_output(['docker','exec','vllm-gemma','cat','/usr/local/lib/python3.12/dist-packages/vllm/parser/gemma4.py'],text=True)
(O/'installed_gemma4_parser.py').write_text(source)
# Execute only the unchanged pure argument-parser functions, avoiding vLLM GPU imports.
tree=ast.parse(source);names={'_strip_partial_delim','_parse_gemma4_args','_parse_gemma4_array'}
ns={'STRING_DELIM':'<|"|>','_DELIM_LEN':5,'_PARTIAL_DELIM_SUFFIXES':tuple('<|"|>'[:k] for k in range(5,0,-1)),'logger':logging.getLogger('diagnostic')}
exec(compile(ast.Module(body=[n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name in names],type_ignores=[]),'<installed-parser-functions>','exec'),ns)
def parse_call(text):
 m=re.search(r'<\|tool_call>call:(\w+)\{(.*)\}(?:<tool_call\|>|<turn\|>)',text,re.S)
 return {'name':m[1],'arguments':ns['_parse_gemma4_args'](m[2])} if m else None
tok=AutoTokenizer.from_pretrained(R/'models/gemma-4-31B-it-qat-w4a16-ct',local_files_only=True)
schema={'type':'function','function':{'name':'edit_file','description':'Replace exact existing text. Provide separate filepath, old_string and new_string string fields.','parameters':{'type':'object','properties':{k:{'type':'string'} for k in ['filepath','old_string','new_string']},'required':['filepath','old_string','new_string']}}}
cases=[{'name':'plain','old':'answer = 1','new':'answer = 2'},{'name':'multiline','old':'def f(x: "Text"):\n    return {"key": x}\n','new':'def f(x: "Text"):\n    return {"key": str(x)}\n'},{'name':'punctuation','old':'value = "你好 `a,b:c` {x}"\n','new':'value = "你好 `a,b:c` {y}"\n'}]
manifest={'pre_run':True,'experiment_id':O.name,'script_sha256':sha(Path(__file__).read_bytes()),'installed_parser_sha256':sha(source.encode()),'models':['gemma-4-31b-it-qat-w4a16-ct','swe_lora'],'adapter_sha256':sha((R/'results/improvement_program_v1/checkpoints/candidate_C_committed_ea90_pointer/adapter_model.safetensors').read_bytes()),'template_sha256':sha((R/'models/gemma-4-31B-it-qat-w4a16-ct/chat_template.jinja').read_bytes()),'cases':cases,'sampling':{'temperature':0,'seed':0,'max_tokens':512},'task_data':False,'tools_execute':False}
(O/'manifest.pre_run.json').write_text(json.dumps(manifest,indent=2,ensure_ascii=False));print(O,flush=True)
# Audit known canonical training calls through exact installed argument parser.
S=importlib.util.spec_from_file_location('train_diag',R/'gemma4-swe/train/train_lora.py');train=importlib.util.module_from_spec(S);S.loader.exec_module(train)
schemas=train._strip_tool_descriptions(train._runtime_tool_schemas());audit=[]
for p in sorted((R/'gemma4-swe/data/improvement_program_v1/sft_candidate4_expanded_acquisition_v1/train').glob('*.json')):
 d=json.loads(p.read_text());messages=d.get('messages',[])
 if not messages:continue
 ids,mask=train.render_messages(tok,messages,False,schemas);fitted=messages;cap=None
 if len(ids)>4096:
  for cap in (2000,1200,800,400,250):
   fitted=train._fit_context(messages,cap);ids,mask=train.render_messages(tok,fitted,False,schemas)
   if len(ids)<=4096:break
 rendered=tok.decode(ids,skip_special_tokens=False)
 calls=[]
 for m in messages:
  for c in m.get('tool_calls',[]):
   f=c.get('function',c);args=f.get('arguments',{})
   if isinstance(args,str):args=json.loads(args)
   calls.append({'name':f.get('name',c.get('function_name')),'arguments':args})
 parsed=[parse_call(m.group(0)) for m in re.finditer(r'<\|tool_call>.*?<tool_call\|>',rendered,re.S)]
 errors=[i for i,(a,b) in enumerate(zip(calls,parsed)) if a!=b]
 edit_errors=[i for i in errors if calls[i]['name']=='edit_file']
 audit.append({'task_id':d.get('task_id',p.stem),'source_sha256':sha(p.read_bytes()),'rendered_tokens':len(ids),'fit_cap':cap,'excluded':len(ids)>4096,'assistant_loss_tokens':sum(mask),'calls':len(calls),'parsed_calls':len(parsed),'exact_roundtrip':len(calls)==len(parsed) and not errors,'mismatch_indexes':errors,'edit_mismatch_indexes':edit_errors})
(O/'training_roundtrip_audit.json').write_text(json.dumps(audit,indent=2));print('training exact roundtrip',sum(x['exact_roundtrip'] for x in audit),'/',len(audit),flush=True)
rows=[]
for model in manifest['models']:
 for case in cases:
  expected={'filepath':'pkg/demo.py','old_string':case['old'],'new_string':case['new']}
  messages=[{'role':'system','content':'Call edit_file once to replace the exact OLD block with the exact NEW block. Preserve real newlines. No explanation.'},{'role':'user','content':'File: pkg/demo.py\nOLD:\n```python\n'+case['old']+'\n```\nNEW:\n```python\n'+case['new']+'\n```'}]
  prompt=tok.apply_chat_template(messages,tools=[schema],tokenize=False,add_generation_prompt=True,enable_thinking=False)
  row={'model':model,'case':case['name'],'expected':expected,'prompt':prompt}
  body={'model':model,'prompt':prompt,'temperature':0,'seed':0,'max_tokens':512,'skip_special_tokens':False}
  start=time.time()
  try:
   req=urllib.request.Request('http://127.0.0.1:8000/v1/completions',data=json.dumps(body).encode(),headers={'Content-Type':'application/json'})
   with urllib.request.urlopen(req,timeout=90) as f:response=json.load(f)
   row.update(response=response,latency_seconds=time.time()-start)
   parsed=parse_call(response['choices'][0]['text']);row['parsed_same_generation']=parsed;row['exact_match']=parsed=={'name':'edit_file','arguments':expected}
   if parsed and row['exact_match']:
    after=case['old'].replace(parsed['arguments']['old_string'],parsed['arguments']['new_string']);row['synthetic_file_result_matches']=after==case['new']
  except Exception as e:row['error']=str(e)
  rows.append(row);(O/'live_results.json').write_text(json.dumps(rows,indent=2,ensure_ascii=False));print(model,case['name'],row.get('exact_match'),row.get('error',''),flush=True)
(O/'report.json').write_text(json.dumps({'manifest_sha256':sha((O/'manifest.pre_run.json').read_bytes()),'training_rows':audit,'live_rows':rows},indent=2,ensure_ascii=False))
