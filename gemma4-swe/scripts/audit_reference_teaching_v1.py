#!/usr/bin/env python3
"""Audit executed reference demonstrations before a learning experiment."""
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / 'gemma4-swe/data/improvement_program_v1'


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    rows = []
    for directory in sorted((ROOT / 'results/improvement_program_v1').glob('reference_agent_loop_*/runs/*')):
        result_path = directory / 'result.json'
        if not result_path.exists():
            continue
        result = json.loads(result_path.read_text())
        try:
            trajectory = json.loads((directory / 'trajectory.json').read_text())
            events = trajectory['events']
            messages = trajectory['messages']
            capture = json.loads((directory / 'patch_capture.json').read_text())
            manifest = json.loads((directory / 'manifest.pre_run.json').read_text())
            patch = directory / 'final.patch'
            evaluated = directory / 'private_replay/evaluator/agent_patch.diff'
            edits = [event for event in events if event['tool'] in {'edit_file', 'write_file'}]
            checks = {
                'public_test_pass': result.get('public_test_pass') is True,
                'private_pass': result.get('private_resolved') is True,
                'exact_patch_evaluated': evaluated.exists() and digest(patch) == digest(evaluated) == result.get('patch_sha256'),
                'task_local_git': capture.get('git_root') == '/workspace' and capture.get('outer_git_used') is False,
                'captured_before_teardown': capture.get('captured_before_sandbox_teardown') is True,
                'same_attempt': result['run_id'] == directory.name == manifest['run_id'],
                'actual_read_edit_submit': any(e['tool'] == 'read_file' for e in events) and bool(edits) and events[-1]['tool'] == 'submit_patch',
                'supplied_localization_masked': all(m.get('loss') is False for m in messages if m.get('role') == 'assistant' and any(c['function']['name'] == 'run_command' and c['function']['arguments'].get('command', '').startswith('find . -type f') for c in m.get('tool_calls', []))),
                'successful_edits': all(e['observation'].get('status') == 'ok' for e in edits),
            }
            row = {'task_id': result['task_id'], 'run_id': directory.name, 'checks': checks,
                   'execution_quality_pass': all(checks.values()),
                   'teaches': ['source inspection', 'grounded edit execution', 'public testing', 'patch submission'],
                   'localization_supplied': True, 'independent_diagnosis_demonstrated': False,
                   'repair_demonstrated': 'REQUIRES_CAUSAL_REVIEW',
                   'test_relevance_review': 'REQUIRED', 'learning_effect': 'UNMEASURED',
                   'training_approved': False, 'data_role': manifest['data_role']}
        except (OSError, KeyError, ValueError) as error:
            row = {'run_id': directory.name, 'training_approved': False, 'error': str(error)}
        rows.append(row)
    report = {'rows': rows, 'execution_quality_pass': sum(r.get('execution_quality_pass', False) for r in rows),
              'learning_validation_required': ['training task evaluation', 'unseen task evaluation', 'retained baseline wins', 'tool errors and timeouts'],
              'training_started': False}
    (DATA / 'reference_teaching_quality_v1.json').write_text(json.dumps(report, indent=2) + '\n')
    print(json.dumps({'audited': len(rows), 'execution_quality_pass': report['execution_quality_pass']}))


if __name__ == '__main__':
    main()
