#!/usr/bin/env python3
"""Read-only task-level tool-policy audit for the reproducible Candidate C baseline."""
from __future__ import annotations
import collections, json, re, statistics
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2]
AUDIT=ROOT/'results/improvement_program_v1/candidate_C_full_development_audit.json'
OUT=ROOT/'gemma4-swe/data/improvement_program_v1'

def main():
    baseline=json.loads(AUDIT.read_text())
    bundles=ROOT/'results/improvement_program_v1'
    rows=[]; bad_types=collections.Counter(); tool_counts=collections.Counter()
    for result in baseline['tasks']:
        d=bundles/result['bundle']
        trace=json.loads((d/result['trajectory_path']).read_text())
        calls=[]
        for si,step in enumerate(trace.get('steps',[])):
            for ci,call in enumerate(step.get('tool_calls',[])):
                fn=call.get('function_name') or ''; args=call.get('arguments') or {}
                problems=[]
                if fn=='edit_file':
                    if not (args.get('filepath') or args.get('path')): problems.append('missing_filepath')
                    if 'old_string' not in args: problems.append('missing_old_string')
                    if 'new_string' not in args: problems.append('missing_new_string')
                    if 'old_string' in args and args.get('old_string')==args.get('new_string'):
                        problems.append('identical_old_new')
                calls.append({'index':len(calls)+1,'step':si,'call_in_step':ci,'name':fn,
                              'arguments':args,'elapsed_s':(call.get('extra') or {}).get('elapsed_s'),
                              'schema_problems':problems})
                tool_counts[fn]+=1
                bad_types.update(problems)
        edit_calls=[c for c in calls if c['name']=='edit_file']
        malformed=[c for c in edit_calls if c['schema_problems']]
        valid_edits=[c for c in edit_calls if not c['schema_problems']]
        first_edit=next((c['index'] for c in edit_calls),None)
        pre_edit=calls[:first_edit-1] if first_edit else calls
        searches_before=sum(1 for c in pre_edit if c['name'] in {'search_similar_code','get_code_neighbors','get_code_subgraph'} or
                            (c['name']=='run_command' and re.search(r'(^|\s)(grep|rg|find)(\s|$)',str(c['arguments'].get('command','')))))
        reads_before=sum(1 for c in pre_edit if c['name']=='read_file')
        sigs=collections.Counter((c['name'],json.dumps(c['arguments'],sort_keys=True,ensure_ascii=False)) for c in calls
                                 if c['name'] in {'read_file','run_command','edit_file'})
        repeated=sum(n-1 for n in sigs.values() if n>1)
        no_patch=not result.get('final_patch_bytes')
        if result['evaluator_resolved']:
            causal='pass'
        elif result['timeout_failure'] and no_patch and malformed:
            causal='tool_schema_failure_plausibly_blocked_progress'
        elif result['timeout_failure'] and no_patch:
            causal='localization_or_reasoning_loop_no_patch'
        elif malformed and valid_edits and not result['evaluator_resolved']:
            causal='malformed_call_recovered_but_patch_failed_evaluator'
        elif result['final_patch_bytes'] and not result['evaluator_resolved']:
            causal='valid_or_recovered_patch_failed_evaluator'
        else:
            causal='mixed_or_unclear'
        rows.append({
            'task_id':result['task_id'],'bundle':result['bundle'],'experiment_id':result['experiment_id'],
            'attempt_id':result['attempt_id'],'historical_v3_label':None,
            'evaluator_pass':result['evaluator_resolved'],'evaluator_exit_code':result['evaluator_exit_code'],
            'timeout_failure':result['timeout_failure'],'duration_seconds':result['duration_seconds'],
            'tool_calls':result['tool_calls'],'tool_counts':dict(collections.Counter(c['name'] for c in calls)),
            'reads_before_first_edit':reads_before,'searches_before_first_edit':searches_before,
            'repeated_identical_tool_calls_beyond_first':repeated,
            'malformed_edit_call_count':len(malformed),'malformed_edit_errors':dict(collections.Counter(p for c in malformed for p in c['schema_problems'])),
            'malformed_calls':[{k:c[k] for k in ('index','step','elapsed_s','arguments','schema_problems')} for c in malformed],
            'later_valid_edit_recovered':bool(valid_edits and malformed),
            'valid_edit_call_count':len(valid_edits),'final_patch_bytes':result['final_patch_bytes'],
            'submit_patch_count':result['submit_patch_count'],'evaluator_patch_pass':result['evaluator_resolved'],
            'causal_interpretation':causal,
            'causal_note':'Observed association only. Evaluator FAIL after a nonempty patch means the malformed call by itself did not explain the failure; hidden semantic correctness is not inferred from tool behavior.'
        })
    failed=[r for r in rows if not r['evaluator_pass']]
    malformed_rows=[r for r in rows if r['malformed_edit_call_count']]
    out={
      'audit_name':'candidate_C_tool_policy_failure_audit_v1','baseline_audit':str(AUDIT.relative_to(ROOT)),
      'baseline_checkpoint_sha256':baseline['checkpoint_sha256'],'task_count':len(rows),
      'evaluator_pass_count':sum(r['evaluator_pass'] for r in rows),'failure_count':len(failed),
      'tool_schema':{'schema_invalid_task_count':sum(not r['schema_valid'] for r in baseline['tasks']),
        'malformed_edit_task_count':len(malformed_rows),'malformed_edit_event_count':sum(r['malformed_edit_call_count'] for r in rows),
        'malformed_edit_error_types':dict(bad_types),'tasks_recovered_to_valid_edit':sum(r['later_valid_edit_recovered'] for r in rows),
        'malformed_then_nonempty_patch_evaluator_fail':sum(bool(r['malformed_edit_call_count'] and r['valid_edit_call_count'] and r['final_patch_bytes'] and not r['evaluator_pass']) for r in rows),
        'malformed_then_no_patch_timeout':sum(bool(r['malformed_edit_call_count'] and not r['final_patch_bytes'] and r['timeout_failure']) for r in rows)},
      'timeouts':{'failed_timeout_count':sum(r['timeout_failure'] for r in rows),
        'with_malformed_edit_and_no_patch':sum(bool(r['timeout_failure'] and r['malformed_edit_call_count'] and not r['final_patch_bytes']) for r in rows),
        'without_malformed_edit_and_no_patch':sum(bool(r['timeout_failure'] and not r['malformed_edit_call_count'] and not r['final_patch_bytes']) for r in rows)},
      'patch_and_submit':{'failed_with_nonempty_final_patch':sum(bool(r['final_patch_bytes'] and not r['evaluator_pass']) for r in rows),
        'failed_with_nonempty_patch_but_no_submit':sum(bool(r['final_patch_bytes'] and not r['evaluator_pass'] and not r['submit_patch_count']) for r in rows),
        'passes_with_nonempty_patch':sum(bool(r['evaluator_pass'] and r['final_patch_bytes']) for r in rows)},
      'tool_call_totals':dict(tool_counts),'median_tool_calls':statistics.median(r['tool_calls'] for r in rows),
      'causal_conclusion':{
        'direct_tool_policy_risk':'Eight failed timeout attempts made malformed edit_file calls and produced no final patch. This is the strongest direct evidence that tool syntax blocked progress, but does not prove a correct solution was otherwise available.',
        'semantic_patch_failures':'Nine tasks with malformed edit calls later made valid edits and nonempty patches, but private evaluation still failed. The malformed calls are not sufficient to explain those failures; RCA/implementation remains implicated.',
        'localization_loops':'Thirty failed timeouts had no malformed edit call and no final patch. Those failures are more consistent with localization/search loops or unresolved reasoning than edit schema.',
        'submit':'A missing submit is not treated as causal when the evaluator already tested a nonempty captured patch and returned FAIL.',
        'overall':'Tool policy is a material but minority failure mechanism. It can plausibly recover some no-patch attempts; it cannot account for the bulk of wrong nonempty patches or search-loop timeouts.'},
      'task_rows':rows,
      'guardrails':{'source_runs_modified':False,'acquisition_corpus_modified':False,'clean_heldout_touched':False,'adapter_modified':False,'training_started':False}
    }
    path=OUT/'candidate_c_tool_policy_failure_audit.json';path.write_text(json.dumps(out,indent=2)+'\n')
    md=['# Candidate C tool-policy failure audit','',f"Checkpoint SHA-256: `{out['baseline_checkpoint_sha256']}`",'',
      '## Summary','',
      f"- DEVELOPMENT tasks: {out['task_count']}; evaluator PASS: {out['evaluator_pass_count']}; FAIL: {out['failure_count']}",
      f"- Malformed `edit_file`: {out['tool_schema']['malformed_edit_task_count']} tasks / {out['tool_schema']['malformed_edit_event_count']} calls ({out['tool_schema']['malformed_edit_error_types']})",
      f"- Of those, {out['tool_schema']['malformed_then_no_patch_timeout']} timed out without a patch; {out['tool_schema']['malformed_then_nonempty_patch_evaluator_fail']} recovered to valid edits and a nonempty patch that still failed evaluation.",
      f"- Failed timeouts with no patch: {out['timeouts']['failed_timeout_count']}; {out['timeouts']['with_malformed_edit_and_no_patch']} had malformed edit calls, while {out['timeouts']['without_malformed_edit_and_no_patch']} did not.",
      f"- Failed nonempty patches: {out['patch_and_submit']['failed_with_nonempty_final_patch']}; missing submit on a patch already evaluated as FAIL is not counted as the cause.",
      '', '## Interpretation','',out['causal_conclusion']['direct_tool_policy_risk'],out['causal_conclusion']['semantic_patch_failures'],out['causal_conclusion']['localization_loops'],out['causal_conclusion']['overall'],'',
      'No hidden gold patch was used to label semantic correctness in this audit. Tool policy is correlated with several failures, but only the eight malformed-call/no-patch timeouts are plausible direct tool-policy blockers; recoverable malformed calls followed by evaluator FAIL remain SWE-policy failures or mixed cases.','',
      '## Task rows','', '| Task | PASS | Timeout | Malformed edits | Recovered valid edit | Patch bytes | Submit | Reads before edit | Searches before edit | Repeated calls | Interpretation |','|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|']
    for r in rows:
      md.append(f"| `{r['task_id']}` | {'yes' if r['evaluator_pass'] else 'no'} | {'yes' if r['timeout_failure'] else 'no'} | {r['malformed_edit_call_count']} | {'yes' if r['later_valid_edit_recovered'] else 'no'} | {r['final_patch_bytes'] or 0} | {r['submit_patch_count']} | {r['reads_before_first_edit']} | {r['searches_before_first_edit']} | {r['repeated_identical_tool_calls_beyond_first']} | {r['causal_interpretation']} |")
    (OUT/'candidate_c_tool_policy_failure_audit.md').write_text('\n'.join(md)+'\n')
    print(json.dumps({'report':str(path.relative_to(ROOT)),'malformed_tasks':len(malformed_rows),
      'malformed_events':sum(r['malformed_edit_call_count'] for r in rows),
      'malformed_no_patch_timeout':out['tool_schema']['malformed_then_no_patch_timeout'],
      'malformed_recovered_patch_fail':out['tool_schema']['malformed_then_nonempty_patch_evaluator_fail'],
      'localization_loop_timeouts':out['timeouts']['without_malformed_edit_and_no_patch']},indent=2))
if __name__=='__main__':main()
