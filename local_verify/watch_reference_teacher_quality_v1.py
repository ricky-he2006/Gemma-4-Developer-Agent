#!/usr/bin/env python3
"""Review completed teacher runs and prepare immutable candidate packages."""
import json
import subprocess
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
BATCH = ROOT / 'results/improvement_program_v1/nemotron_reference_teacher_bank_v1'
OUT = ROOT / 'results/improvement_program_v1/reference_teacher_quality_watch_v1'


def main():
    OUT.mkdir(exist_ok=False)
    reviewed = {}
    while True:
        results = json.loads((BATCH / 'results.json').read_text())
        for row in results['rows']:
            task = row['task_id']
            if task in reviewed:
                continue
            path = Path(row['run_result']) if row.get('run_result') else None
            if not path or not path.exists():
                reviewed[task] = {'category': 'infrastructure_or_setup_failure', 'training_approved': False}
                continue
            result = json.loads(path.read_text())
            error = result.get('evaluator_row', {}).get('error', '')
            if 'Context variable not found' in error:
                category = 'instruction_template_failure_fixed_retry_queued'
            elif 'timeout' in error.lower():
                category = 'timeout_requires_trace_review'
            elif not row['private_pass']:
                category = 'patch_failure_requires_semantic_review'
            else:
                category = 'private_pass_pending_teaching_audit'
            review = {'category': category, 'training_approved': False, 'attempt_result': str(path),
                      'public_feedback_only': True, 'reference_supervised': True}
            if row['private_pass'] and row['schema_valid']:
                target = ROOT / 'gemma4-swe/data/improvement_program_v1/reference_teacher_training_bank_v1' / task
                command = [str(ROOT / '.venv/bin/python'), str(ROOT / 'gemma4-swe/scripts/prepare_reference_teacher_training_v1.py'),
                           '--run', str(path.parents[1]), '--output', str(target)]
                with (OUT / (task + '.log')).open('w') as log:
                    process = subprocess.run(command, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT)
                review['packaging_pass'] = process.returncode == 0
                review['package_path'] = str(target)
            reviewed[task] = review
            temporary = OUT / 'review.tmp'
            temporary.write_text(json.dumps({'tasks': reviewed, 'training_started': False}, indent=2))
            temporary.replace(OUT / 'review.json')
        stage = json.loads((BATCH / 'status.json').read_text())['stage']
        if stage != 'running':
            return
        time.sleep(15)


if __name__ == '__main__':
    main()
