from pathlib import Path
import subprocess,glob,json,datetime
R=Path.cwd();O=R/'experiments/exp_G002_rft_v2_gate';dirs=glob.glob('results/improvement_program_v1/candidate_exp_G002_rft_v2_val32_c*');rows=[json.loads(l) for d in dirs for l in (Path(d)/'results/task_results.jsonl').read_text().splitlines() if l.strip()];assert len(rows)==32 and len({r['instance_id'] for r in rows})==32
score=subprocess.check_output([str(R/'.venv/bin/python'),'experiments/eval_helper.py','G001_rft_v2',*dirs],text=True);(O/'original_val32_score.txt').write_text(score)
manifest=json.loads((R/'experiments/exp_G002_rft_v2/data/manifest.json').read_text());entry='\n\n## '+datetime.datetime.now(datetime.timezone.utc).isoformat()+' — G001_rft_v2 completed val32 and safety audit\n\n'
entry+='Training lineage: 81 training examples / 57 unique tasks, 77 unique patch hashes (G001 retention + Pass@8 + Super teacher/upsampling per Cursor takeover). Pass@8: 728 attempts, 76 passing rollouts /18 tasks. Heldout overlap: 0.\n\n```text\n'+score+'```\n\n'
entry+='ADK validation OK. Both LlmAgent subagents declare gemma-4-e4b-it-qat-w4a16-ct; root SequentialAgent must omit model (schema forbids it). eval_config has exactly sample submission four evaluation keys, no custom keys. Exact Kaggle vLLM0.19.1/TP4 activation remains uncertified: local vLLM0.29-dev/TP1. Bounded clone uses 24 calls,24 turns,3-minute session,30s commands. No Kaggle submission or challenger packaging authorized by this audit. Protected artifacts remain untouched.\n'
p=R/'SANDBOX_JOURNAL.md';marker='— G001_rft_v2 completed val32 and safety audit'
if marker not in p.read_text():
 with p.open('a') as f:f.write(entry)
print(score)
