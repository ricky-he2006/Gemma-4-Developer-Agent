#!/usr/bin/env python3
"""Bounded teacher retries using solver-visible evidence only."""
import json
import shutil
import subprocess
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'results/improvement_program_v1/nemotron_feedback_loop_v1'
TASK = 'fastapi_14258'
PYTHON = ROOT / '.venv/bin/python'


def latest():
    return max((ROOT / 'results/improvement_program_v1').glob('glm53_provenanced_fastapi_14258_*'), key=lambda p: p.name)


def main():
    OUT.mkdir(exist_ok=False)
    plan = {'task_id': TASK, 'max_additional_attempts': 2,
            'feedback_assisted': True, 'feedback_sources': ['solver public tool log', 'previous submitted patch'],
            'hidden_test_details_exposed': False}
    (OUT / 'manifest.pre_run.json').write_text(json.dumps(plan, indent=2))
    previous = latest()
    deadline = time.monotonic() + 900
    while not (previous / 'run_result.json').exists():
        if time.monotonic() > deadline:
            raise RuntimeError('Existing attempt did not finalize')
        time.sleep(10)
    for index in range(1, 3):
        result = json.loads((previous / 'attempt_1/attempt.result.json').read_text())
        if result.get('evaluator_row', {}).get('resolved'):
            (OUT / 'status.json').write_text(json.dumps({'stage': 'private_PASS_pending_teaching_audit', 'run': str(previous)}))
            return
        # The solver log contains its own tool observations. Private evaluation
        # is stored separately in hidden_eval and is never read for feedback.
        public_log = previous / 'attempt_1/eval_results/logs' / (TASK + '.log')
        patch = previous / 'attempt_1/eval_results/patches' / (TASK + '.patch')
        feedback = '\n\nReview your previous attempt using this recorded public workflow and submitted patch. Reproduce relevant behavior with public tests, inspect errors, and correct defects. Verify the final code after your last edit.\n'
        feedback += public_log.read_text()[-18000:] if public_log.exists() else 'Public log unavailable.'
        feedback += '\nPrevious submitted patch\n' + (patch.read_text() if patch.exists() else 'No patch captured.')
        submission = OUT / ('solver_' + str(index))
        shutil.copytree(ROOT / 'submissions/nemotron_ultra_teacher_retry_v1', submission)
        prompt = submission / 'prompts/system.md'
        prompt.write_text(prompt.read_text() + feedback)
        driver = OUT / ('driver_' + str(index) + '.py')
        source = (ROOT / 'local_verify/nemotron_ultra_attempt_v1.py').read_text()
        source = source.replace('ROOT = Path(__file__).resolve().parents[1]', 'ROOT = Path(' + repr(str(ROOT)) + ')')
        source = source.replace('SOURCE_SUBMISSION = ROOT / "submissions" / "nemotron_ultra_teacher_v1"', 'SOURCE_SUBMISSION = Path(' + repr(str(submission)) + ')')
        driver.write_text(source)
        (OUT / 'status.json').write_text(json.dumps({'stage': 'feedback_attempt', 'index': index, 'previous_run': str(previous)}))
        with (OUT / ('attempt_' + str(index) + '.log')).open('w') as log:
            subprocess.run([str(PYTHON), str(driver), '--task', TASK, '--run', '--max-minutes', '8', '--max-tool-calls', '50', '--process-timeout-seconds', '660', '--selection-gold-informed'], cwd=ROOT, stdout=log, stderr=subprocess.STDOUT, check=True)
        previous = latest()
    (OUT / 'status.json').write_text(json.dumps({'stage': 'bounded_retries_complete_pending_review', 'run': str(previous)}))


if __name__ == '__main__':
    main()
