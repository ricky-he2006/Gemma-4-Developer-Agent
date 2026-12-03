"""Infrastructure checks; these are never counted as solver pytest runs."""
import json
from pathlib import Path
from unittest.mock import patch

import codex_teacher_sweep as sweep


def test_three_attempt_cap_and_completed_restart(tmp_path):
    task = {'instance_id': 'example_1'}
    launches = []

    def attempt(task, number, timeout):
        launches.append(number)
        path = tmp_path / task['instance_id'] / f'attempt_{number}/metadata.json'
        meta = {'resolved': False, 'solution_eligible': False, 'evaluator_version': sweep.EVALUATOR_VERSION}
        sweep.dump(path, meta)
        return meta

    with patch.object(sweep, 'OUT', tmp_path), patch.object(sweep, 'attempt', attempt):
        sweep.process_task(task, 60)
        assert launches == [1, 2, 3]
        sweep.process_task(task, 60)
        assert launches == [1, 2, 3]


def test_stop_on_verified_solution(tmp_path):
    launches = []

    def attempt(task, number, timeout):
        launches.append(number)
        return {'resolved': True, 'solution_eligible': True}

    with patch.object(sweep, 'OUT', tmp_path), patch.object(sweep, 'attempt', attempt):
        sweep.process_task({'instance_id': 'example_1'}, 60)
    assert launches == [1]


def test_missing_final_submission_preserves_real_pytest_and_edit_evidence(tmp_path):
    events = [
        {'type': 'item.completed', 'item': {'type': 'command_execution', 'command': 'python -m pytest tests/test_issue.py', 'aggregated_output': '1 failed', 'exit_code': 1}},
        {'type': 'item.completed', 'item': {'type': 'file_change', 'changes': [{'path': 'package/core.py'}]}},
        {'type': 'item.completed', 'item': {'type': 'command_execution', 'command': 'python -m pytest tests/test_issue.py', 'aggregated_output': '1 passed', 'exit_code': 0}},
    ]
    (tmp_path / 'trajectory.jsonl').write_text('\n'.join(json.dumps(e) for e in events))
    result = sweep.signals(tmp_path)
    assert result['real_pytest']
    assert result['pytest_failure_repair_success']
    assert not result['final_submission_occurred']
    assert result['tool_call_count'] == 3


def test_pytest_mention_is_not_execution_evidence(tmp_path):
    event = {'type': 'item.completed', 'item': {'type': 'command_execution', 'command': 'cat pytest.ini', 'aggregated_output': '[pytest]\n', 'exit_code': 0}}
    (tmp_path / 'trajectory.jsonl').write_text(json.dumps(event))
    assert not sweep.signals(tmp_path)['real_pytest']


def test_snapshot_uses_exact_base_without_later_history(tmp_path):
    mirror = tmp_path / '.cache/repos/example'
    mirror.mkdir(parents=True)
    def git(*args):
        return sweep.subprocess.check_output(['git', '-C', str(mirror), *args], text=True).strip()
    git('init', '-q')
    git('config', 'user.name', 'Test')
    git('config', 'user.email', 'test@local')
    (mirror / 'file.txt').write_text('base\n')
    git('add', '-A')
    git('commit', '-qm', 'base')
    base = git('rev-parse', 'HEAD')
    (mirror / 'later.txt').write_text('must not reach solver\n')
    git('add', '-A')
    git('commit', '-qm', 'later')
    out = tmp_path / 'results'
    out.mkdir()
    with patch.object(sweep, 'ROOT', tmp_path), patch.object(sweep, 'OUT', out):
        archive = sweep.snapshot({'instance_id': 'example_1', 'repo': 'org/example', 'base_commit': base})
    extraction = tmp_path / 'extracted'
    extraction.mkdir()
    with sweep.tarfile.open(archive) as tf:
        tf.extractall(extraction, filter='data')
    repo = extraction / 'repo'
    assert (repo / 'file.txt').read_text() == 'base\n'
    assert not (repo / 'later.txt').exists()
    assert sweep.subprocess.check_output(['git', '-C', str(repo), 'rev-list', '--count', 'HEAD'], text=True).strip() == '1'
