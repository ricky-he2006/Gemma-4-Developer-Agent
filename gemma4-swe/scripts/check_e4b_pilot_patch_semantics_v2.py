#!/usr/bin/env python3
"""Focused offline before/after checks; not a substitute for full evaluator replay."""
import ast, asyncio, hashlib, json, subprocess, tarfile, tempfile
from pathlib import Path
from types import SimpleNamespace
R=Path(__file__).resolve().parents[2];D=R/'gemma4-swe/data/improvement_program_v1';DATA=D/'e4b_patch_decision_pilot_v2'
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def isolated(source,name,namespace):
    node=next(n for n in ast.parse(source).body if getattr(n,'name',None)==name)
    module=ast.Module(body=[ast.ImportFrom(module='__future__',names=[ast.alias(name='annotations')],level=0),node],type_ignores=[])
    exec(compile(ast.fix_missing_locations(module),'isolated_actual_source','exec'),namespace)
    return namespace[name]
class File:pass
class Upload:
    async def read(self):return b'payload'
class Form(dict):
    def items(self):
        return ((k,v[-1] if isinstance(v,list) else v) for k,v in super().items())
    def getlist(self,k):
        v=self[k];return v if isinstance(v,list) else [v]
def check(tid,source):
    if tid=='rich_3006':
        ns={'__name__':'semantic_check'};exec(compile(source,'actual_repr','exec'),ns)
        class AlwaysEqual:
            def __eq__(self,other):return True
        default=AlwaysEqual()
        @ns['auto']
        class Example:
            def __init__(self,value=default):self.value=value
        row=list(Example().__rich_repr__())[0]
        return isinstance(row,tuple) and row[0]=='value' and len(row)==3
    if tid=='fastapi_14786':
        fn=isolated(source,'get_authorization_scheme_param',{})
        return fn('Bearer  token  ')==('Bearer','token') and fn(None)==('','')
    if tid=='rich_3905':
        node=next(n for n in ast.parse(source).body if isinstance(n,ast.ClassDef) and n.name=='Progress')
        method=next(n for n in node.body if getattr(n,'name',None)=='stop')
        ns={};exec(compile(ast.Module(body=[method],type_ignores=[]),'actual_stop','exec'),ns)
        results=[]
        for disabled in [True,False]:
            output=[];obj=SimpleNamespace(disable=disabled,live=SimpleNamespace(stop=lambda:None),console=SimpleNamespace(is_interactive=False,is_jupyter=False,print=lambda:output.append('newline')))
            ns['stop'](obj);results.append(len(output))
        return results==[0,1]
    namespace={'temp_pydantic_v1_params':SimpleNamespace(File=File),'params':SimpleNamespace(File=File),'UploadFile':Upload,'_get_multidict_value':lambda f,body:body[f.alias],'is_bytes_field':lambda f:f.alias=='upload','is_bytes_sequence_field':lambda f:False,'value_is_sequence':lambda v:isinstance(v,(list,tuple))}
    fn=isolated(source,'_extract_form_body',namespace)
    if tid=='fastapi_11194':
        fields=[SimpleNamespace(alias='text',field_info=object()),SimpleNamespace(alias='upload',field_info=File())]
        result=asyncio.run(fn(fields,Form(text='hello',upload=Upload())))
        return result['text']=='hello' and result['upload']==b'payload'
    if tid=='fastapi_14303':
        fields=[SimpleNamespace(alias='declared',field_info=object())]
        result=asyncio.run(fn(fields,Form(declared='one',extra=['two','three'],single='four')))
        return result['extra']==['two','three'] and result['single']=='four'
    raise AssertionError(tid)
rows=[]
for record_path in sorted((DATA/'train').glob('*.json')):
    if record_path.name=='manifest.json':continue
    record=json.loads(record_path.read_text());tid=record['task_id'];p=record['provenance'];bundle=R/Path(p['source_trace_path']).parents[2];pre=json.loads((bundle/'manifest.pre_run.json').read_text());snapshot=R/pre['task_snapshots'][tid]['path'];patch=R/p['source_patch_path'];assert sha(snapshot)==p['snapshot_fingerprint'];assert sha(patch)==p['final_patch_sha256']
    with tarfile.open(snapshot) as archive,tempfile.TemporaryDirectory() as temporary:
        rel=next(line[6:] for line in patch.read_text().splitlines() if line.startswith('+++ b/'))
        member=next(m for m in archive.getmembers() if m.name.endswith('/'+rel));before=archive.extractfile(member).read().decode();target=Path(temporary)/rel;target.parent.mkdir(parents=True);target.write_text(before)
        subprocess.run(['patch','--batch','-p1','-i',str(patch)],cwd=temporary,check=True,capture_output=True)
        after=target.read_text();ast.parse(after)
        # Some focused cases (e.g. plain dict preserving a list) pass before too;
        # report honestly rather than claim the check demonstrates that regression.
        before_ok=check(tid,before);after_ok=check(tid,after);assert after_ok,tid
        rows.append({'task_id':tid,'patch_sha256':sha(patch),'snapshot_sha256':sha(snapshot),'exact_snapshot_binding':True,'python_parse_valid':True,'focused_before_pass':before_ok,'focused_after_pass':after_ok,'scope':'isolated actual function with controlled inputs; not full integration proof'})
report={'rows':rows,'all_focused_checks_pass':all(r['focused_after_pass'] for r in rows),'no_gold_used':True,'private_evaluator_binding':'unchanged exact source replay in each dataset record','training_started':False};(DATA/'focused_patch_semantics.json').write_text(json.dumps(report,indent=2)+'\n');print(json.dumps(report,indent=2))
