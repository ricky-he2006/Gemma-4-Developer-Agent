"""Repackage existing pure Python installations as offline wheels, without downloads.

Run inside an existing local dependency container. No task data is involved.
"""
import base64
import csv
import hashlib
import importlib.metadata as md
import io
from pathlib import Path
import zipfile

DEST = Path('/tmp/codex_teacher_wheels')
DEST.mkdir(exist_ok=True)
NAMES = ['python-multipart', 'email-validator', 'dnspython', 'PyJWT', 'attrs', 'sortedcontainers']
for name in NAMES:
    dist = md.distribution(name)
    normalized = dist.metadata['Name'].replace('-', '_').replace('.', '_')
    files = {}
    for entry in dist.files or []:
        path = str(entry)
        if '..' in Path(path).parts or '__pycache__' in path or path.endswith(('.pyc', '/RECORD', '/direct_url.json')):
            continue
        source = dist.locate_file(entry)
        if source.is_file():
            if '.so' in source.name:
                raise RuntimeError(f'Not a pure Python distribution: {name}')
            files[path] = source.read_bytes()
    info = next(p.rsplit('/', 1)[0] for p in files if p.endswith('.dist-info/METADATA'))
    files[info + '/WHEEL'] = b'Wheel-Version: 1.0\nGenerator: local-offline-repack\nRoot-Is-Purelib: true\nTag: py3-none-any\n'
    record = io.StringIO()
    writer = csv.writer(record, lineterminator='\n')
    for path, content in files.items():
        digest = base64.urlsafe_b64encode(hashlib.sha256(content).digest()).decode().rstrip('=')
        writer.writerow([path, 'sha256=' + digest, len(content)])
    writer.writerow([info + '/RECORD', '', ''])
    files[info + '/RECORD'] = record.getvalue().encode()
    output = DEST / f'{normalized}-{dist.version}-py3-none-any.whl'
    with zipfile.ZipFile(output, 'w', zipfile.ZIP_DEFLATED) as wheel:
        for path, content in files.items():
            wheel.writestr(path, content)
    print(output.name)
