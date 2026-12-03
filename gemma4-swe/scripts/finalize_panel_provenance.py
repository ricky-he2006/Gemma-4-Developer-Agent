#!/usr/bin/env python3
"""Attach exact trace/patch/evaluator file hashes to a completed panel run."""
from __future__ import annotations
import argparse, hashlib, json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]

def sha(p: Path) -> str | None:
    if not p.is_file(): return None
    h=hashlib.sha256()
    with p.open('rb') as f:
        for b in iter(lambda:f.read(4*1024*1024),b''): h.update(b)
    return h.hexdigest()

def main():
    ap=argparse.ArgumentParser(); ap.add_argument('experiment_dir',type=Path); a=ap.parse_args()
    exp=a.experiment_dir if a.experiment_dir.is_absolute() else ROOT/a.experiment_dir
    pre=json.loads((exp/'manifest.pre_run.json').read_text())
    rd=exp/'results'
    exact_results = rd/'task_results.jsonl'
    summary_results = rd/'summary.jsonl'
    source = exact_results if exact_results.is_file() else summary_results
    rows=[json.loads(x) for x in source.read_text().splitlines() if x.strip()] if source.is_file() else []
    out=[]
    for r in rows:
        tid=r['instance_id']; safe=tid.replace('/','__')
        trace=(rd/r['trajectory_path']) if r.get('trajectory_path') else rd/'traces'/f'trace_{safe}.json'
        patch=(rd/r['evaluated_patch_path']) if r.get('evaluated_patch_path') else rd/'patches'/f'{safe}.patch'
        generated=(rd/r['generated_patch_path']) if r.get('generated_patch_path') else rd/'patches'/f'{safe}.generated.patch'
        log=rd/'logs'/f'{safe}.log'
        trace_data=json.loads(trace.read_text()) if trace.is_file() else {}
        calls=[]
        for s in trace_data.get('steps',[]):
            for c in s.get('tool_calls',[]): calls.append(c)
        submits=sum(1 for c in calls if c.get('function_name')=='submit_patch')
        malformed=[]
        for c in calls:
            if c.get('function_name')=='edit_file':
                args=c.get('arguments') or {}
                if not all(k in args for k in ('filepath','old_string','new_string')):
                    malformed.append('edit_file_missing_required_argument')
        pre_snap=pre['task_snapshots'].get(tid,{})
        trace_hash=sha(trace); patch_hash=sha(patch)
        recorded_trace_hash=r.get('trajectory_sha256')
        recorded_patch_hash=r.get('evaluated_patch_sha256')
        snap_hash=(pre['task_snapshots'].get(tid) or {}).get('sha256')
        checkpoint_hash=(pre.get('checkpoint_sha256') or pre.get('adapter_sha256'))
        patch_bound=bool(
            exact_results.is_file() and r.get('patch_evaluator_same_call') is True
            and patch_hash and recorded_patch_hash == patch_hash
            and trace_hash and (not recorded_trace_hash or recorded_trace_hash == trace_hash)
            and r.get('snapshot_sha256') == snap_hash
            and r.get('checkpoint_sha256') == checkpoint_hash
        )
        out.append({
            'task_id':tid,'attempt_id':r.get('attempt_id') or f"{pre['experiment_id']}:{tid}:1",
            'snapshot_path':pre_snap.get('path'),'snapshot_sha256':pre_snap.get('sha256'),
            'checkpoint_sha256':(pre.get('checkpoint_sha256') or pre.get('adapter_sha256')),
            'trajectory_path':str(trace.relative_to(exp)) if trace.is_file() else None,
            'trajectory_sha256':trace_hash,
            'generated_patch_path':str(generated.relative_to(exp)) if generated.is_file() else None,
            'generated_patch_sha256':sha(generated),
            'generated_patch_bytes':generated.stat().st_size if generated.is_file() else None,
            'final_patch_path':str(patch.relative_to(exp)) if patch.is_file() else None,
            'final_patch_sha256':patch_hash,'final_patch_bytes':patch.stat().st_size if patch.is_file() else None,
            'log_path':str(log.relative_to(exp)) if log.is_file() else None,'log_sha256':sha(log),
            'evaluator_resolved':bool(r.get('resolved')),'evaluator_exit_code':r.get('test_exit_code',r.get('exit_code')),
            'evaluator_error':r.get('error'),'evaluator_patch_size':r.get('evaluator_patch_size',r.get('agent_patch_size')),
            'tool_calls':len(calls),'submit_patch_count':submits,
            'malformed_edit_calls':malformed,'patch_evaluator_same_run':patch_bound,
            'attempt_snapshot_checkpoint_match':bool(
                r.get('attempt_id') and r.get('snapshot_sha256') == snap_hash
                and r.get('checkpoint_sha256') == checkpoint_hash
            ),
            'provenance_status':'valid' if patch_bound else 'UNKNOWN',
            'exact_evaluator_reference':('Swegemma TaskResult and persisted evaluator-effective patch from same evaluate_task call'
                                         if patch_bound else f'Only {source.name if source.is_file() else "no result row"}; exact evaluated patch hash not retained'),
        })
    dest=exp/'run_result.finalized.json'
    manifest_complete=bool(pre.get('pre_run')) and not any(
        (exp/name).is_file() for name in ('manifest.corrections.json','manifest.environment_addendum.json')
    )
    report={'experiment_id':pre['experiment_id'],'candidate':pre['candidate_label'],
            'task_count':len(out),'result_source':source.name if source.is_file() else None,
            'pre_run_manifest_complete':manifest_complete,
            'exact_patch_linked_tasks':sum(x['patch_evaluator_same_run'] for x in out),
            'note':('Legacy panel rows without retained patch are explicitly UNKNOWN. ' +
                    'For this initial Candidate B run, evaluator sandbox image was added after the first task began; see environment addendum.'),
            'tasks':out}
    dest.write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps({'path':str(dest.relative_to(ROOT)),'tasks':len(out),'evaluator_pass':sum(x['evaluator_resolved'] for x in out),'exact_patch_linked':report['exact_patch_linked_tasks']},indent=2))
if __name__=='__main__': main()
