"""Teacher-only offline setup; retain original harness configuration behavior.

After the harness's broad optional-dependency install, resolve the repository's
actual core constraints against the same local wheels. This avoids selecting
an incompatible newest Starlette merely because it is present in /wheels.
"""
import importlib.util
from pathlib import Path
import subprocess
import sys

spec = importlib.util.spec_from_file_location('original_setup', '/sandbox/original_setup.py')
original = importlib.util.module_from_spec(spec)
spec.loader.exec_module(original)
original.main()
base = [sys.executable, '-m', 'pip', 'install', '--no-index', '--find-links=/wheels', '--no-build-isolation']
# Match every target's declared pytest upper bound; the wheelhouse carries 8.3.4.
subprocess.run(base + ['pytest>=7.1.3,<9'], check=True)
if '--fast-path' not in sys.argv and '-f' not in sys.argv:
    subprocess.run(base + ['-e', '/workspace'], check=True)
    # Generic optional HTTP/form test dependencies, sourced exclusively offline.
    for name in ['python-multipart', 'email-validator', 'PyJWT']:
        if any(Path('/wheels').glob(name.replace('-', '_') + '-*.whl')):
            subprocess.run(base + [name], check=True)
