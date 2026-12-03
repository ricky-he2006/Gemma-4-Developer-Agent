import json,re
from pathlib import Path
O=Path('experiments/exp_G002_rft_v2_gate');p=O/'repo_disjoint_tasks.jsonl';original=O/'repo_disjoint_tasks.raw_bug_patches.jsonl'
assert not original.exists();original.write_bytes(p.read_bytes());rows=[]
for l in p.read_text().splitlines():
 r=json.loads(l);lines=r['patch'].splitlines(True);out=[];i=0
 while i<len(lines):
  s=lines[i]
  if s.startswith('--- '):out.extend([s.replace('--- a/','+++ b/',1),lines[i+1].replace('+++ b/','--- a/',1)]);out[-2:]=out[-2:][::-1];i+=2;continue
  if s.startswith('@@ '):s=re.sub(r'^@@ -([^ ]+) \+([^ ]+) @@',r'@@ -\2 +\1 @@',s)
  elif s.startswith('+'):s='-'+s[1:]
  elif s.startswith('-'):s='+'+s[1:]
  elif s.startswith('index '):s=re.sub(r'index ([^.]+)\.\.([^ ]+)',r'index \2..\1',s)
  out.append(s);i+=1
 r['patch']=''.join(out);r['gold_patch_direction']='reverse of source bug-injection patch';rows.append(r)
p.write_text(''.join(json.dumps(r)+'\n' for r in rows))
