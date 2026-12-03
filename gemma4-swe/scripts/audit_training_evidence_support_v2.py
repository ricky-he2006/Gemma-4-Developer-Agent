import importlib.util,json,re,ast,logging
from pathlib import Path
from transformers import AutoTokenizer
R=Path.cwd();O=R/'results/improvement_program_v1/protocol_training_v2_20261116T192053Z_03b6e7'
s=importlib.util.spec_from_file_location('tr',R/'gemma4-swe/train/train_lora.py');tr=importlib.util.module_from_spec(s);s.loader.exec_module(tr)
tok=AutoTokenizer.from_pretrained(R/'models/gemma-4-31B-it-qat-w4a16-ct',local_files_only=True);schemas=tr._strip_tool_descriptions(tr._runtime_tool_schemas())
source=(O/'installed_gemma4_parser.py').read_text();ns={'STRING_DELIM':'<|"|>','_DELIM_LEN':5,'_PARTIAL_DELIM_SUFFIXES':tuple('<|"|>'[:k] for k in range(5,0,-1)),'logger':logging.getLogger('diag')};exec(compile(ast.Module(body=[n for n in ast.parse(source).body if isinstance(n,ast.FunctionDef) and n.name in {'_strip_partial_delim','_parse_gemma4_args','_parse_gemma4_array'}],type_ignores=[]),'parser','exec'),ns)
def args(c):
 f=c.get('function',c);a=f.get('arguments',{});return f.get('name'),json.loads(a) if isinstance(a,str) else a

def obs_text(m):
 c=m.get('content','')
 if not isinstance(c,str):return ''
 try:
  d=json.loads(c)
  return '\n'.join(str(v) for v in d.values()) if isinstance(d,dict) else c
 except Exception:return c

def same(a,b):
 if a==b:return True
 if isinstance(a,bool):return b==str(a).lower()
 if isinstance(a,(int,float)):return b==str(a)
 return False
rows=[]
for p in sorted((R/'gemma4-swe/data/improvement_program_v1/sft_candidate4_expanded_acquisition_v1/train').glob('*.json')):
 d=json.loads(p.read_text());ms=d.get('messages',[])
 if not ms:continue
 ids,mask=tr.render_messages(tok,ms,False,schemas);fitted=ms;cap=None
 if len(ids)>4096:
  for cap in (2000,1200,800,400,250):
   fitted=tr._fit_context(ms,cap);ids,mask=tr.render_messages(tok,fitted,False,schemas)
   if len(ids)<=4096:break
 text=tok.decode(ids,skip_special_tokens=False);parsed=[]
 for m in re.finditer(r'<\|tool_call>call:(\w+)\{(.*?)\}<tool_call\|>',text,re.S):parsed.append((m[1],ns['_parse_gemma4_args'](m[2])))
 expected=[args(c) for m in ms for c in m.get('tool_calls',[])];mismatches=[]
 for i,(a,b) in enumerate(zip(expected,parsed)):
  if a[0]!=b[0] or a[1].keys()!=b[1].keys() or any(not same(v,b[1].get(k)) for k,v in a[1].items()):mismatches.append({'index':i,'expected':a,'parsed':b})
 edits=[]
 for i,m in enumerate(ms):
  for c in m.get('tool_calls',[]):
   name,a=args(c)
   if name!='edit_file':continue
   old=a.get('old_string','')
   before='\n'.join(obs_text(x) for x in ms[:i] if x.get('role')=='tool');after='\n'.join(obs_text(x) for x in fitted[:i] if x.get('role')=='tool')
   edits.append({'old_string_chars':len(old),'old_string_supported_by_prior_tool_text_before_fit':bool(old) and old in before,'old_string_supported_by_prior_tool_text_after_fit':bool(old) and old in after})
 rows.append({'task_id':d.get('task_id',p.stem),'fit_cap':cap,'typed_roundtrip_valid':len(parsed)==len(expected) and not mismatches,'mismatches':mismatches,'edits':edits})
report={'method':'exact old_string substring in prior decoded tool values; absence is evidence-availability warning, not proof edit was impossible; excludes user text and edits may draw on multiple partial observations','rows':rows,'typed_roundtrip_valid':sum(r['typed_roundtrip_valid'] for r in rows),'tasks':len(rows),'edits_supported_before':sum(e['old_string_supported_by_prior_tool_text_before_fit'] for r in rows for e in r['edits']),'edits_supported_after':sum(e['old_string_supported_by_prior_tool_text_after_fit'] for r in rows for e in r['edits']),'edits':sum(len(r['edits']) for r in rows)}
(O/'training_evidence_support.json').write_text(json.dumps(report,indent=2));print({k:v for k,v in report.items() if k not in ['rows','method']})
