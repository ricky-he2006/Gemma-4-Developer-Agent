import json,glob,collections
rows=[json.loads(l) for f in glob.glob('results/improvement_program_v1/candidate_exp_G001_pass8_k*_c*/results/task_results.jsonl') for l in open(f) if l.strip()];wins=[r for r in rows if r.get('resolved')];print('Pass8 completed',len(rows),'/728; passing',len(wins),'; solved tasks',len({r['instance_id'] for r in wins}))
