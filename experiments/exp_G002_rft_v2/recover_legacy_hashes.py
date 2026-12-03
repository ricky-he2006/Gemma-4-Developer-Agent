from pathlib import Path
import json,hashlib,tarfile,tempfile,subprocess,re,ast,shlex
R=Path.cwd();out=R/'experiments/exp_G002_rft_v2/source_patch_legacy';out.mkdir(exist_ok=True);audit=[]
def git(ws,*args,check=True):return subprocess.run(['git','-c','core.hooksPath=/dev/null',*args],cwd=ws,capture_output=True,check=check)
for p in sorted((R/'experiments/exp_G001_sft82/data').glob('*.json')):
 if p.name=='manifest.json':continue
 r=json.loads(p.read_text())
 if not r.get('final_patch_sha256'):continue
 tid=r['instance_id'];snap=(R/'results/swesmith_distill/snapshots'/f'{tid}.tgz') if tid.startswith('pytest-dev__') else R/'gemma-4-developer-agent/snapshots'/f'{tid}.tgz';assert snap.is_file(),snap
 diffs=[];expected=[];suspicious=[];args_by_id={};file_ops=[]
 for m in r['messages']:
  if m.get('role')=='assistant':
   for c in m.get('tool_calls',[]):
    fn=c['function'];a=fn.get('arguments',{});a=json.loads(a) if isinstance(a,str) else a;args_by_id[c.get('id')]=(fn['name'],a)
    if fn['name']=='run_command' and re.search(r'\bsed\s+-i|write_text\(|open\([^\n]+[\"\']w',a.get('command','')):suspicious.append(a['command'][:180])
  if m.get('role')!='tool':continue
  try:o=json.loads(m.get('content','{}'))
  except:
   raw=m.get('content','').replace('\\"','"');match=re.search(r'"status"\s*:\s*"([^"]+)"',raw)
   if m.get('name')=='edit_file' and match:o={'status':match[1]}
   else:continue
  if isinstance(o.get('output'),str):
   try:
    nested=json.loads(o['output'])
    if isinstance(nested,dict):o.update(nested)
   except (ValueError,TypeError):pass
  if m.get('name')=='run_command' and o.get('exit_code')==0:
   command=args_by_id[m.get('tool_call_id')][1].get('command','').removeprefix('cd /workspace && ').replace(' 2>&1','')
   try:argv=shlex.split(command)
   except ValueError:argv=[]
   if (len(argv)==3 and argv[0]=='mv' and all(not Path(x).is_absolute() and '..' not in Path(x).parts for x in argv[1:])) or (len(argv)==4 and argv[:2]==['sed','-i'] and not Path(argv[-1]).is_absolute() and '..' not in Path(argv[-1]).parts):file_ops.append(argv)
  if m.get('name')=='edit_file' and o.get('status')!='error' and (o.get('status')=='ok' or o.get('exit_code')==0):
   if o.get('diff'):
    assert not o.get('is_truncated');diffs.append(o['diff'])
   else:diffs.append(args_by_id[m.get('tool_call_id')][1])
  if m.get('name')=='submit_patch' and o.get('status') in ['ok','submitted']:expected.append(o.get('patch_size',o.get('patch_chars')))
 with tempfile.TemporaryDirectory(prefix='g001_patch_replay_') as d:
  ws=Path(d)
  with tarfile.open(snap) as t:t.extractall(ws,filter='data')
  git(ws,'add','-A');git(ws,'-c','user.name=Audit','-c','user.email=audit@local','commit','--allow-empty','-qm','Replay baseline')
  baseline=git(ws,'rev-parse','HEAD').stdout.decode().strip()
  for diff in diffs:
   if isinstance(diff,dict):
    target=ws/diff['filepath'].removeprefix('/workspace/');text=target.read_text();old=diff['old_string'];new=diff['new_string'];assert old in text,(p.name,'old_string mismatch');target.write_text(text.replace(old,new,-1 if diff.get('allow_multiple') else 1));continue
   diff=re.sub(r'(?m)^(--- a/|\+\+\+ b/)/workspace/',r'\1',diff)
   res=subprocess.run(['git','apply','--whitespace=nowarn','-'],cwd=ws,input=diff.encode(),capture_output=True)
   assert res.returncode==0,(p.name,res.stderr.decode()[:500])
  
  for operation in file_ops:subprocess.run(operation,cwd=ws,check=True,capture_output=True)
  git(ws,'add','-N','.');patch=git(ws,'diff','--binary',baseline).stdout
  literal_files={}
  if expected and len(patch)!=expected[-1]:
   for m in r['messages']:
    if m.get('role')!='assistant':continue
    for call in m.get('tool_calls',[]):
     fn=call['function'];a=fn.get('arguments',{});a=json.loads(a) if isinstance(a,str) else a
     if fn['name']!='run_command':continue
     cmd=a.get('command','');codes=re.findall(r"cat <<'EOF' > /tmp/[^\n]+\n(.*?)\nEOF",cmd,re.S)
     try:
      tokens=shlex.split(cmd)
      if '-c' in tokens:codes.append(tokens[tokens.index('-c')+1])
     except ValueError:pass
     for code in codes:
      try:tree=ast.parse(code)
      except SyntaxError:continue
      for node in ast.walk(tree):
       if not isinstance(node,ast.With):continue
       for item in node.items:
        c=item.context_expr
        if not (isinstance(c,ast.Call) and isinstance(c.func,ast.Name) and c.func.id=='open' and len(c.args)>1 and isinstance(item.optional_vars,ast.Name)):continue
        try:filename=ast.literal_eval(c.args[0]);mode=ast.literal_eval(c.args[1])
        except (ValueError,TypeError):continue
        if not isinstance(filename,str) or not isinstance(mode,str) or 'w' not in mode or Path(filename).is_absolute() or '..' in Path(filename).parts:continue
        chunks=[]
        for statement in node.body:
         if not isinstance(statement,ast.Expr) or not isinstance(statement.value,ast.Call):continue
         write=statement.value
         if isinstance(write.func,ast.Attribute) and isinstance(write.func.value,ast.Name) and write.func.value.id==item.optional_vars.id and write.func.attr=='write' and write.args:
          try:value=ast.literal_eval(write.args[0])
          except (ValueError,TypeError):continue
          if isinstance(value,str):chunks.append(value)
        if chunks:literal_files[filename]=''.join(chunks)
   for filename,content in literal_files.items():
    target=ws/filename;target.parent.mkdir(parents=True,exist_ok=True);target.write_text(content)
   git(ws,'add','-N','.');patch=git(ws,'diff','--binary',baseline).stdout
  h=hashlib.sha256(patch).hexdigest();matches=bool(expected and len(patch.decode())==expected[-1]);target=out/(p.stem+'.patch');target.write_bytes(patch)
  audit.append({'source_path':str(p.relative_to(R)),'task_id':tid,'patch_sha256':h,'historical_patch_sha256':r.get('final_patch_sha256'),'artifact_hash_matches':((R/'gemma4-swe/data/teacher_acquisition_v1/teacher_acquisition_raw_v1'/tid/'final.diff').is_file() and hashlib.sha256((R/'gemma4-swe/data/teacher_acquisition_v1/teacher_acquisition_raw_v1'/tid/'final.diff').read_bytes()).hexdigest()==h),'replayed_file_ops':file_ops,'patch_path':str(target.relative_to(R)),'patch_bytes':len(patch),'recorded_patch_chars':expected[-1] if expected else None,'size_matches':matches,'suspicious_commands':suspicious,'replayed_literal_files':list(literal_files)})
  print(p.name,'size',len(patch),'expected',expected[-1] if expected else None,'match',matches,flush=True)
(out/'audit.json').write_text(json.dumps(audit,indent=2));print('RECOVERED',len(audit),'SIZE_MATCHES',sum(r['size_matches'] for r in audit),flush=True)
