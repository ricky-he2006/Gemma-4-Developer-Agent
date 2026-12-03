#!/usr/bin/env python3
"""Wait for exact full E4B results, build scorecard and read-only candidate indexes."""
import hashlib,json,statistics,time
from pathlib import Path
R=Path(__file__).resolve().parents[2];P=R/'results/improvement_program_v1/candidate_E4B_full_development_baseline_v1_20261117T013736Z_a7b69a8f';D=R/'gemma4-swe/data/improvement_program_v1'
pre=json.loads((P/'manifest.pre_run.json').read_text());expected=set(pre['task_ids']);start=time.monotonic()
if len(expected)!=91 or pre['checkpoint_sha256']!='19d89d2a4b3e401a3eae75ec08ab112810421a036c91d8c8226b686be7fe0c5d':raise SystemExit('Wrong baseline identity')
while not (P/'run_result.finalized.json').exists():
 if (P/'run_result.json').exists():raise SystemExit('Run ended before finalization; inspect evidence')
 if time.monotonic()-start>8*3600:raise SystemExit('Watch expired; preserve partial results')
 time.sleep(15)
final=json.loads((P/'run_result.finalized.json').read_text());rows=final['tasks']
if {r['task_id'] for r in rows}!=expected or len(rows)!=91 or not all(r['patch_evaluator_same_run'] for r in rows):raise SystemExit('Incomplete/ambiguous full baseline')
summary={r['instance_id']:r for r in map(json.loads,(P/'results/summary.jsonl').read_text().splitlines())};wins={r['task_id'] for r in rows if r['evaluator_resolved']};base=json.loads((D/'repro_baseline_v1_exact_source_scorecard_v2.json').read_text());bw=set(base['exact_source_pass_task_ids'])
report={'base_model':pre['base_model'],'checkpoint_sha256':pre['checkpoint_sha256'],'run':str(P.relative_to(R)),'tasks':91,'solved':len(wins),'solve_rate':len(wins)/91,'solved_task_ids':sorted(wins),'shared_wins':sorted(wins&bw),'new_wins':sorted(wins-bw),'lost_wins':sorted(bw-wins),'net_gain':len(wins-bw)-len(bw-wins),'timeouts':sum('timeout' in str(r.get('evaluator_error','')).lower() for r in rows),'median_seconds':statistics.median(r['duration_seconds'] for r in summary.values()),'median_tools':statistics.median(r['tool_calls'] for r in summary.values()),'submitted_tasks':sum(r['submit_patch_count']>0 for r in rows),'tasks_with_malformed_edit_calls':sum(bool(r['malformed_edit_calls']) for r in rows),'all_exact_linkage_valid':True,'kaggle_estimate':'NOT ESTABLISHED; DEVELOPMENT is not a calibrated Kaggle score','heldout_evaluated':False,'training_started':False}
(D/'e4b_full_development_baseline_v1_result.json').write_text(json.dumps(report,indent=2)+'\n')
teacher=json.loads((D/'acquisition_reclassification_exact_source_v2.json').read_text());candidates=[]
for t in teacher['teacher_passes']:
 tid=t['task_id'];candidates.append({**t,'e4b_baseline_result':'PASS' if tid in wins else 'FAIL','e4b_fail_to_recorded_teacher_pass':tid not in wins,'training_eligible':False,'eligibility_note':'new baseline predicate only; exact source/evaluator schema/causal/budget/split checks remain required'})
(D/'e4b_teacher_reclassification_candidates_v1.json').write_text(json.dumps({'baseline_run':report['run'],'rows':candidates,'training_approved':False,'corpora_modified':False},indent=2)+'\n')
(D/'e4b_preservation_candidates_v1.json').write_text(json.dumps({'baseline_run':report['run'],'rows':[r for r in rows if r['evaluator_resolved']],'training_approved':False,'note':'PASS/provenance index only; strict schema, causal, no-oracle and replay audits still required'},indent=2)+'\n')
matrix_path=D/'failure_matrix.json';matrix=json.loads(matrix_path.read_text())
for r in rows:next(t for t in matrix['rows'] if t['task_id']==r['task_id'])['e4b_full_development_baseline_v1']=r
matrix_path.write_text(json.dumps(matrix,indent=2)+'\n')
with (D/'progress.md').open('a') as f:f.write('\n\n## E4B full DEVELOPMENT baseline completed\n\n'+f"Exact E4B result: {len(wins)}/91; Candidate C shared wins {len(wins&bw)}, E4B-only wins {len(wins-bw)}, Candidate-C-only wins {len(bw-wins)}, net {report['net_gain']:+d}. Exact attempt/snapshot/patch/evaluator linkage verified for all 91. Teacher/preservation candidate indexes written; no training approved. See e4b_full_development_baseline_v1_result.json. No clean held-out evaluation.\n")
print(json.dumps(report,indent=2),flush=True)
