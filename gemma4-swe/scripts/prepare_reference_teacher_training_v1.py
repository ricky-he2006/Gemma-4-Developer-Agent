#!/usr/bin/env python3
"""Package actual reference-supervised workflows without rewriting evidence."""
import argparse
import hashlib
import json
from pathlib import Path
from traces_to_v10 import atif_to_messages
from sanitize_sft_tool_schema import process_record

ROOT = Path(__file__).resolve().parents[2]


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--run', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    run = args.run.resolve()
    manifest_path = run / 'manifest.pre_run.json'
    manifest = json.loads(manifest_path.read_text())
    result = json.loads((run / 'attempt_1/attempt.result.json').read_text())
    assert manifest['oracle_assistance'] is True
    assert result['task_id'] in json.loads((ROOT / 'local_verify/split.json').read_text())['dev']
    assert manifest['reference_patch_passed_to_agent'] is True
    assert result['evaluator_resolved'] and result['evaluator_bound_to_attempt_outputs']
    patch = Path(result['patch_path'])
    trace = Path(result['trajectory_path'])
    assert sha(patch) == result['patch_sha256'] and sha(trace) == result['trajectory_sha256']
    messages, calls = atif_to_messages(json.loads(trace.read_text()))
    _, errors, _ = process_record({'messages': messages}, normalize=False)
    assert not errors, errors
    tests = []
    for call in calls:
        if call['name'] != 'run_command' or 'pytest' not in call['arguments'].get('command', ''):
            continue
        obs = json.loads(call['observation'])
        tests.append({'command': call['arguments']['command'], 'exit_code': obs.get('exit_code'),
                      'stdout': obs.get('stdout', ''), 'pipeline': '|' in call['arguments']['command']})
    assert any(' passed' in t['stdout'] for t in tests)
    # Preserve teacher text in raw trace. Supervise actions without teaching
    # unverified prose claims. Context retains every real observation.
    for message in messages:
        if message['role'] == 'assistant':
            message['loss'] = bool(message.get('tool_calls'))
            if message.get('tool_calls'):
                message['content'] = ''
                for call in message['tool_calls']:
                    command = call['function']['arguments'].get('command', '')
                    if 'pytest' in command and '|' in command:
                        message['loss'] = False
    first = next(m for m in messages if m.get('tool_calls'))
    first['loss'] = False  # initial localization was supplied by the reference
    args.output.mkdir(parents=True, exist_ok=False)
    record = {'task_id': result['task_id'], 'messages': messages,
              'data_role': 'ORACLE_REFERENCE_SUPERVISED_TEACHER',
              'gold_exposed': True, 'training_eligible': False,
              'provenance': {'source_manifest': str(manifest_path.relative_to(ROOT)),
                             'manifest_sha256': sha(manifest_path), 'attempt_id': result['attempt_id'],
                             'snapshot_sha256': result['snapshot_sha256'], 'raw_trajectory_sha256': sha(trace),
                             'patch_sha256': sha(patch)},
              'curation': {'assistant_prose_supervised': False, 'initial_localization_supervised': False,
                           'observations_preserved': True}}
    target = args.output / 'workflow.json'
    target.write_text(json.dumps(record, indent=2) + '\n')
    report = {'private_pass': True, 'schema_valid': True, 'public_tests': tests,
              'workflow_sha256': sha(target), 'reference_exposed': True,
              'training_gate_ready': False,
              'remaining_checks': ['direct public test rerun with reliable exit status', 'student token budget', 'grounded edit and discovery review',
                                   'task-disjoint train and internal evaluation split',
                                   'explicit reference-supervised trainer configuration'],
              'training_started': False}
    (args.output / 'readiness.json').write_text(json.dumps(report, indent=2) + '\n')
    print(json.dumps({'packaged': str(args.output), 'private_pass': True, 'training_gate_ready': False}))


if __name__ == '__main__':
    main()
