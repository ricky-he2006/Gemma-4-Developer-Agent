#!/usr/bin/env python3
"""Sequential reference-supervised teacher collection with immutable runs."""
import hashlib
import json
import shutil
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / 'gemma4-swe/data/improvement_program_v1'
BANK = DATA / 'public_reference_patch_bank_v3'
OUT = ROOT / 'results/improvement_program_v1/nemotron_reference_teacher_remaining27_v1'


def main():
    OUT.mkdir(exist_ok=False)
    stage = json.loads((BANK / 'staging_manifest.json').read_text())
    validation = json.loads((BANK / 'validation_manifest.json').read_text())
    prior_plan = json.loads((ROOT / 'results/improvement_program_v1/nemotron_reference_teacher_bank_v1/manifest.pre_run.json').read_text())
    eligible = {entry['task_id'] for entry in stage['records']} - set(prior_plan['task_ids'])
    targets = [t for t in stage['records'] if t['task_id'] in eligible and t['task_id'] != 'fastapi_14258']
    targets.sort(key=lambda t: (t['candidate_patch_bytes'], t['task_id']))
    plan = {'task_ids': [t['task_id'] for t in targets], 'data_role': 'ORACLE_REFERENCE_SUPERVISED_TEACHER',
            'gold_exposed': True, 'private_tests_supplied': False, 'one_attempt_per_task': True,
            'sequential': True, 'initial_review_batch_size': 3, 'training_started': False}
    (OUT / 'manifest.pre_run.json').write_text(json.dumps(plan, indent=2))
    original = ROOT / 'submissions/nemotron_reference_teacher_grounded_v2'
    original_meta = json.loads((original / 'reference_provenance.json').read_text())
    driver_source = (ROOT / 'local_verify/nemotron_reference_grounded_v2.py').read_text()
    driver_source = driver_source.replace('http://127.0.0.1:8900/health', 'http://127.0.0.1:8903/health').replace('\"GLM_NIM_RPM\": \"8\"', '\"GLM_NIM_RPM\": \"4\"')
    import time
    (OUT / 'status.json').write_text(json.dumps({'stage': 'waiting_for_current_batch', 'total': len(targets)}))
    while json.loads((ROOT / 'results/improvement_program_v1/nemotron_reference_teacher_bank_v3_resume/status.json').read_text())['stage'] == 'running':
        time.sleep(15)
    rows = []
    for entry in targets:
        task = entry['task_id']
        folder = OUT / task
        folder.mkdir()
        submission = folder / 'submission'
        shutil.copytree(original, submission)
        reference = BANK / entry['candidate_patch_path']
        assert hashlib.sha256(reference.read_bytes()).hexdigest() == entry['candidate_patch_sha256']
        prompt = submission / 'prompts/system.md'
        text = prompt.read_text()
        start = text.index('```diff\n') + len('```diff\n')
        end = text.index('\n```', start)
        prompt.write_text(text[:start] + reference.read_text() + text[end:])
        (submission / 'reference_provenance.json').write_text(json.dumps({
            'task_id': task, 'reference_patch_sha256': entry['candidate_patch_sha256'],
            'data_role': plan['data_role'], 'gold_exposed': True, 'private_tests_supplied': False}, indent=2))
        source = driver_source.replace('ROOT = Path(__file__).resolve().parents[1]', 'ROOT = Path(' + repr(str(ROOT)) + ')')
        source = source.replace('SOURCE_SUBMISSION = ROOT / "submissions" / "nemotron_reference_teacher_grounded_v2"', 'SOURCE_SUBMISSION = Path(' + repr(str(submission)) + ')')
        source = source.replace(original_meta['reference_patch_sha256'], entry['candidate_patch_sha256'])
        # Reference training may include baseline wins and already-solved teacher
        # tasks. Split and snapshot checks below these acquisition filters remain.
        start = source.index('    if args.task not in target_rows or args.task not in baseline_rows:')
        end = source.index('    sys.path.insert(0,', start)
        source = source[:start] + '    if args.task not in baseline_rows:\n        raise SystemExit("Missing baseline snapshot provenance")\n\n' + source[end:]
        driver = folder / 'driver.py'
        driver.write_text(source)
        (OUT / 'status.json').write_text(json.dumps({'stage': 'running', 'task_id': task, 'completed': len(rows), 'total': len(targets)}, indent=2))
        with (folder / 'run.log').open('w') as log:
            process = subprocess.run([str(ROOT / '.venv/bin/python'), str(driver), '--task', task, '--run', '--max-minutes', '8', '--max-tool-calls', '40', '--process-timeout-seconds', '660', '--selection-gold-informed'], cwd=ROOT, stdout=log, stderr=subprocess.STDOUT)
        matches = sorted((ROOT / 'results/improvement_program_v1').glob('nemotron_reference_grounded_v2_' + task + '_*'))
        result_path = matches[-1] / 'attempt_1/attempt.result.json' if matches else None
        result = json.loads(result_path.read_text()) if result_path and result_path.exists() else {}
        rows.append({'task_id': task, 'process_returncode': process.returncode, 'private_pass': result.get('evaluator_resolved') is True,
                     'schema_valid': result.get('tool_schema_validation', {}).get('valid') is True,
                     'run_result': str(result_path) if result_path else None, 'training_approved': False})
        (OUT / 'results.json').write_text(json.dumps({'rows': rows, 'training_started': False}, indent=2))
        if len(rows) == 3 and all(r['process_returncode'] != 0 for r in rows):
            (OUT / 'status.json').write_text(json.dumps({'stage': 'initial_batch_failed_review_required', 'completed': len(rows)}))
            return
    (OUT / 'status.json').write_text(json.dumps({'stage': 'collection_complete_pending_quality_audit', 'completed': len(rows)}))


if __name__ == '__main__':
    main()
