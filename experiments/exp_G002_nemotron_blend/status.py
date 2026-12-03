import glob,json
for name,pat in [('verify_fix','results/improvement_program_v1/candidate_exp_G001_verify_fix_val32_c*/results/task_results.jsonl'),('Nemotron','experiments/exp_G002_nemotron_blend/teacher_c*/results/task_results.jsonl')]:
 rows=[json.loads(l) for f in glob.glob(pat) for l in open(f) if l.strip()]
 print(name,'completed',len(rows),'resolved',sum(bool(r.get('resolved')) for r in rows),'solved',[r['instance_id'] for r in rows if r.get('resolved')])
