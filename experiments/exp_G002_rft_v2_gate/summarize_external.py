from pathlib import Path
import json,re,statistics
O=Path('experiments/exp_G002_rft_v2_gate');gold={r['instance_id']:r for r in map(json.loads,(O/'repo_disjoint_tasks.jsonl').read_text().splitlines())}
def files(p):return set(re.findall(r'^\+\+\+ b/(\S+)',p,re.M))
report={}
for policy in ['rft','onpolicy']:
 rows=[]
 for out in O.glob(f'results_{policy}_c*'):
  summaries={r['instance_id']:r for r in map(json.loads,(out/'summary.jsonl').read_text().splitlines())}
  for r in map(json.loads,(out/'task_results.jsonl').read_text().splitlines()):
   tid=r['instance_id'];p=(out/r['evaluated_patch_path']).read_text();s=summaries[tid];rows.append({'task_id':tid,'repo':gold[tid]['repo'],'resolved':r['resolved'],'right_file':bool(files(p)&files(gold[tid]['patch'])),'non_empty':bool(p.strip()),'seconds':s['duration_seconds'],'tools':s['tool_calls'],'error':r['error']})
 assert len(rows)==16 and len({r['task_id'] for r in rows})==16
 report[policy]={'n':16,'resolved':sum(r['resolved'] for r in rows),'right_file':sum(r['right_file'] for r in rows),'non_empty':sum(r['non_empty'] for r in rows),'mean_seconds':round(statistics.mean(r['seconds'] for r in rows),2),'avg_tools':round(statistics.mean(r['tools'] for r in rows),2),'solved_task_ids':[r['task_id'] for r in rows if r['resolved']],'rows':rows}
(O/'comparison.json').write_text(json.dumps(report,indent=2));print(json.dumps({k:{kk:vv for kk,vv in v.items() if kk!='rows'} for k,v in report.items()},indent=2))
