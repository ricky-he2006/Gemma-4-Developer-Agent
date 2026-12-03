"""Private teacher evaluator with independent protected-path restoration.

The original bulk checkout aborts if any candidate-added test was not present
at baseline. Restore tracked paths individually so new paths cannot prevent
restoration of existing protected tests. Scoring otherwise remains unchanged.
"""
import importlib.util
import sys

spec = importlib.util.spec_from_file_location('original_evaluator', '/opt/verify/original_evaluator.py')
original = importlib.util.module_from_spec(spec)
spec.loader.exec_module(original)


def reset_protected(test_patch_text, agent_patch_text):
    protected = set(original.patch_files(test_patch_text))
    protected.update(p for p in original.patch_files(agent_patch_text)
                     if original.is_protected_test_path(p) or original.is_runner_config(p))
    for path in sorted(protected):
        original.sh(['git', '-C', str(original.WS), 'checkout', 'HEAD', '--', path], timeout=300)
        original.sh(['git', '-C', str(original.WS), 'clean', '-f', '--', path], timeout=300)
    print(f'[reset] independently restored protected paths: {sorted(protected)}', file=sys.stderr)


original.reset_protected = reset_protected
if __name__ == '__main__':
    sys.exit(original.main())
