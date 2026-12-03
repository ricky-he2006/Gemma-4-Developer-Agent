from pathlib import Path
import json,random,re
O=Path('experiments/exp_G002_rft_v2_gate');p=O/'repo_disjoint_tasks.jsonl';(O/'initial16_repaired.jsonl').write_bytes(p.read_bytes());checks=json.loads((O/'environment_check_results.json').read_text());(O/'initial16_oracle_results.json').write_text(json.dumps(checks,indent=2));good={x['task_id'] for x in checks if x['gold_patch_passed']};initial=[json.loads(l) for l in p.read_text().splitlines()];selected=[r for r in initial if r['instance_id'] in good];seen={r['instance_id'] for r in initial};candidates=json.loads((O/'extra_candidates.json').read_text());random.Random(2941).shuffle(candidates)
for r in candidates:
 if r['instance_id'] in seen:continue
 lines=r['patch'].splitlines(True);out=[];i=0
 while i<len(lines):
  s=lines[i]
  if s.startswith('--- '):out.extend([lines[i+1].replace('+++ b/','--- a/',1),s.replace('--- a/','+++ b/',1)]);i+=2;continue
  if s.startswith('@@ '):s=re.sub(r'^@@ -([^ ]+) \+([^ ]+) @@',r'@@ -\2 +\1 @@',s)
  elif s.startswith('+'):s='-'+s[1:]
  elif s.startswith('-'):s='+'+s[1:]
  elif s.startswith('index '):s=re.sub(r'index ([^.]+)\.\.([^ ]+)',r'index \2..\1',s)
  out.append(s);i+=1
 r['patch']=''.join(out);r['test_files']=sorted({x.split('::')[0] for x in r['FAIL_TO_PASS']});r['PASS_TO_PASS']=[x for x in r.get('PASS_TO_PASS',[]) if x.split('::')[0] in r['test_files']][:20];selected.append(r)
 if len(selected)==28:break
p.write_text(''.join(json.dumps(r)+'\n' for r in selected));print('checking',len(selected),'candidates including',len(good),'already valid')
