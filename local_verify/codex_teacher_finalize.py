#!/usr/bin/env python3
"""Finalize the blind teacher dataset/report from immutable solver evidence.

No model calls, downloads, gold patches, or training. Hidden evaluation logs
are consulted only for offline classification after each solver has ended.
"""
import hashlib
import json
from pathlib import Path
import re
import statistics

import codex_teacher_sweep as sweep


def classify(directory, report):
    log = directory / 'hidden_eval/pytest.log'
    text = log.read_text() if log.exists() else ''
    if report.get('resolved'):
        return 'resolved'
    if report.get('error'):
        return 'patch_apply_or_evaluator_error'
    missing = re.findall(r"ModuleNotFoundError: No module named ['\"]([^'\"]+)", text)
    if missing:
        return 'missing_offline_dependency:' + ','.join(sorted(set(missing)))
    if 'ERROR collecting' in text:
        return 'test_collection_error'
    if report.get('pytest_exit_code') == -1:
        return 'test_timeout'
    return 'hidden_tests_failed'


def compare(baseline, attempted, solved):
    common = set(baseline) & attempted
    out = {
        'common_tasks': len(common),
        'both_solved': sorted(i for i in common if baseline[i] and i in solved),
        'teacher_wins': sorted(i for i in common if not baseline[i] and i in solved),
        'both_failed': sorted(i for i in common if not baseline[i] and i not in solved),
        'baseline_only': sorted(i for i in common if baseline[i] and i not in solved),
        'missing_baseline': sorted(attempted - baseline.keys()),
        'codex_solve_rate_on_common_tasks': len(common & solved) / len(common) if common else None,
        'baseline_solve_rate_on_common_tasks': sum(baseline[i] for i in common) / len(common) if common else None,
    }
    out['counts'] = {k: len(v) for k, v in out.items() if isinstance(v, list)}
    return out


def main():
    root = sweep.OUT
    split = json.loads((sweep.ROOT / 'local_verify/split.json').read_text())
    ids = sorted(set(split['dev']) - set(split['val']) - sweep.HOLDOUT)
    assert not set(ids) & (set(split['val']) | sweep.HOLDOUT)
    classifications = {}
    for path in root.glob('*/attempt_*/metadata.json'):
        directory = path.parent
        meta = json.loads(path.read_text())
        assert meta['task_id'] in ids
        assert 1 <= meta['attempt'] <= 3
        sig = sweep.signals(directory)
        meta.update(sig)
        if meta.get('recovered_after_interruption') and meta.get('runtime_is_upper_bound'):
            trajectory = directory / 'trajectory.jsonl'
            prompt = directory / 'solver_prompt.txt'
            meta['runtime_seconds'] = max(0, trajectory.stat().st_mtime - prompt.stat().st_mtime)
            meta['runtime_source'] = 'solver prompt and last trajectory event file timestamps'
            meta['runtime_is_upper_bound'] = False
        ev = json.loads((directory / 'hidden_eval/report.json').read_text())
        meta['private_hidden_evaluation_result'] = ev
        meta['evaluation_classification'] = classify(directory, ev)
        classifications[str(directory.relative_to(root))] = meta['evaluation_classification']
        assert meta['resolved'] == ev['resolved']
        meta['solution_eligible'] = bool(meta['no_forbidden_information'] and meta['no_web'] and
                                         meta['real_edit'] and sig['real_pytest'] and ev['resolved'])
        meta['end_to_end_eligible'] = meta['solution_eligible'] and sig['final_submission_occurred']
        meta['patch_sha256'] = hashlib.sha256((directory / 'final.diff').read_bytes()).hexdigest()
        meta['shell_edit_commands'] = [c for c in meta['commands'] if re.search(r'apply_patch|write_text|write_bytes|sed -i|cat .*>', c['command'])]
        sweep.dump(path, meta)
    summary = sweep.report(ids)
    attempts = [json.loads(p.read_text()) for p in root.glob('*/attempt_*/metadata.json')]
    summary['pytest_failure_repair_success'] = sum(a.get('pytest_failure_repair_success', False) for a in attempts)
    attempted = {a['task_id'] for a in attempts}
    solved = {a['task_id'] for a in attempts if a['resolved']}
    summary['evaluation_classifications_by_attempt'] = classifications
    histogram = {}
    for kind in classifications.values():
        histogram[kind] = histogram.get(kind, 0) + 1
    summary['evaluation_classification_counts'] = histogram
    unresolved = attempted - solved
    summary['unresolved_with_missing_offline_dependencies'] = sorted({a['task_id'] for a in attempts if a['task_id'] in unresolved and a['evaluation_classification'].startswith('missing_offline_dependency:')})
    summary['tasks_exhausted_three_attempts'] = sorted(i for i in unresolved if sum(a['task_id'] == i for a in attempts) == 3)
    frozen = json.loads((root / 'frozen_baselines.json').read_text())
    comparisons = {}
    union = {}
    for label, baseline in frozen['gemma'].items():
        values = {i: bool(row['resolved']) for i, row in baseline.items()}
        comparisons[label] = compare(values, attempted, solved)
        comparisons[label]['source'] = frozen['sources'][label]
        for iid, value in values.items():
            union[iid] = union.get(iid, False) or value
    comparisons['frozen_gemma_or_submission_2'] = compare(union, attempted, solved)
    qwen = {i: any(row['resolved'] for row in aa) for i, aa in frozen['qwen'].items()}
    comparisons['qwen_teacher_clean'] = compare(qwen, attempted, solved)
    comparisons['qwen_teacher_clean']['historical_attempt_counts'] = {i: len(aa) for i, aa in frozen['qwen'].items()}
    comparisons['qwen_teacher_clean']['note'] = 'Qwen historical clean pilot has different coverage and retry counts; common-task rates are reported separately.'
    qwen3 = {i: any(row['resolved'] for row in aa if row['attempt'] <= 3) for i, aa in frozen['qwen'].items()}
    comparisons['qwen_teacher_first_three_attempts'] = compare(qwen3, attempted, solved)
    summary['comparisons'] = comparisons
    summary['teacher_wins'] = comparisons['frozen_gemma_or_submission_2']['teacher_wins']
    summary['gemma_and_codex_solved'] = comparisons['frozen_gemma_or_submission_2']['both_solved']
    summary['gemma_and_codex_failed'] = comparisons['frozen_gemma_or_submission_2']['both_failed']
    summary['teacher_win_count'] = len(summary['teacher_wins'])
    summary['training_started'] = False
    sweep.export_dataset(summary)
    sweep.dump(root / 'report.json', summary)
    def percent(value):
        return f'{value:.1%}' if value is not None else 'N/A'
    lines = ['# Codex blind SWE teacher', '',
             f"Status: {'complete' if summary['complete'] else 'in progress'}. Development tasks only; all validation and Rich4 tasks excluded.", '',
             '| Metric | Result |', '|---|---|',
             f'| Development tasks attempted | {len(attempted)}/{len(ids)} |']
    for n in (1, 2, 3):
        s = summary[f'solve@{n}']
        lines.append(f"| solve@{n} (cumulative) | {s['solved']}/{s['denominator']} ({percent(s['rate'])}) |")
    for label, key in [('Total solved', 'total_solved'), ('Total unresolved', 'total_unresolved'),
                       ('Total attempts', 'total_attempts'), ('Solution eligible trajectories', 'solution_eligible_trajectories'),
                       ('End-to-end eligible trajectories', 'end_to_end_eligible_trajectories'),
                       ('Pytest failure → repair → success', 'pytest_failure_repair_success')]:
        lines.append(f'| {label} | {summary[key]} |')
    for label, field in [('Successful runtime (seconds)', 'runtime_seconds'), ('Successful tool calls', 'tool_call_count')]:
        m = summary[field]
        lines.append(f"| {label}: average / median | {m['average']} / {m['median']} |")
    lines += [f"| Codex solve rate | {percent(summary['codex_teacher_solve_rate'])} |", '',
              '## Frozen Gemma / Submission 2 comparison', '',
              f"Gemma solved and Codex solved: **{len(summary['gemma_and_codex_solved'])}**. "
              f"Gemma failed and Codex solved (TEACHER WINS): **{summary['teacher_win_count']}**. "
              f"Both failed: **{len(summary['gemma_and_codex_failed'])}**.", '',
              'This aggregate marks Gemma solved if either the frozen Gemma development run or frozen Submission 2 solved it. Separate baseline comparisons and task lists appear in the JSON report.', '',
              '## Repository breakdown', '', '| Repository | Attempted | Solved | Unresolved |', '|---|---|---|---|']
    for repo, data in summary['by_repository'].items():
        lines.append(f"| {repo} | {data['attempted']}/{data['eligible']} | {data['solved']} | {len(data['unresolved'])} |")
    q = comparisons['qwen_teacher_clean']
    lines += ['', '## Qwen comparison', '',
              f"Common tasks: {q['common_tasks']}; Codex solve rate {percent(q['codex_solve_rate_on_common_tasks'])}; "
              f"Qwen solve rate {percent(q['baseline_solve_rate_on_common_tasks'])}. "
              f"Codex only: {q['counts']['teacher_wins']}; Qwen only: {q['counts']['baseline_only']}; both solved: {q['counts']['both_solved']}; both failed: {q['counts']['both_failed']}.", '',
              q['note'], '', '## Unresolved tasks', '', ', '.join(sorted(unresolved)) or 'None.', '',
              '## Evaluation limits', '',
              f"Unresolved tasks with missing offline test dependencies: {len(summary['unresolved_with_missing_offline_dependencies'])}. "
              'Collection/dependency errors are distinguished from assertion failures in the JSON report. No dependencies were downloaded and no substitute test implementations were introduced.', '',
              summary['comparison_notes'], '',
              '## Dataset', '',
              '`dataset/verified_trajectories.jsonl` preserves every solution eligible attempt. '
              '`dataset/selected_trajectories.jsonl` selects one verified candidate per task, using investigation evidence, real tests, patch size, and efficiency in that order. '
              'Raw trajectories, inference records, patches, and private evaluation results remain in each attempt directory. '
              'The exported training records contain no hidden test patch or gold patch.', '',
              'Expected submission for these CLI sessions is a completed final response with the patch left in the working tree. '
              'Actual submit_patch calls are recorded separately. Eligibility never requires a final submission for a verified solution; only end-to-end eligibility does.', '',
              'No LoRA training or training pipeline changes were started.', '']
    (root / 'report.md').write_text('\n'.join(lines))
    print(json.dumps({k: summary[k] for k in ('complete', 'development_tasks_attempted', 'total_solved', 'total_unresolved', 'total_attempts', 'teacher_win_count')}, indent=2))


if __name__ == '__main__':
    main()
