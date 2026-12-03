#!/usr/bin/env python3
"""Blind, offline-tool Codex development sweep; never trains.

Only the outer process reads task metadata. Solver containers receive a
base snapshot, problem statement, offline dependencies and Codex executable.
Their only host channel is a POST /v1/responses inference broker. Hidden
evaluation runs after the solver exits, in a separate networkless container.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timedelta
import fcntl
import hashlib
import http.client
import http.server
import json
import os
import re
import shlex
from pathlib import Path
import shutil
import socketserver
import statistics
import subprocess
import tempfile
import tarfile
import threading
from zoneinfo import ZoneInfo
import time
import uuid
import zipfile

ROOT = Path(__file__).resolve().parents[1]
PKG = ROOT / 'gemma-4-developer-agent'
OUT = ROOT / 'results/codex_teacher'
IMAGE = 'gemma4-sandbox:local'
HOLDOUT = {'rich_2943', 'rich_3468', 'rich_4077', 'rich_3278'}
MODEL = 'gpt-6.1-sol'
EVALUATOR_VERSION = 'offline-protected-restore-pytest8-v4'
PROMPT_PROFILE = 'standard'
EXPERIMENT_ID = None
COMPETITION_MCP = False
BASELINE_SYSTEM_PROMPT = None
PROMPT_PROFILES = {
    'standard': (
        'Work independently. Investigate relevant tests and callers, make a minimal fix, run real targeted pytest, '
        'and repair visible failures as needed. '
    ),
    'localization_evidence_v1': (
        'Work independently and localize before proposing a fix. Classify inspected evidence as IMPLEMENTATION, '
        'TEST, CALLER, or DOC/EXAMPLE. For a library behavior bug, inspect package implementation and directly '
        'relevant tests/callers before settling on root cause; docs/examples can provide context but are not enough '
        'to establish implementation behavior. If evidence points only to docs/examples, keep localizing. Make a '
        'minimal fix, run real targeted pytest, and repair visible failures as needed. '
    ),
    'localization_source_only_v2': (
        'Work independently and localize before proposing a fix. Classify inspected evidence as IMPLEMENTATION, '
        'TEST, CALLER, or DOC/EXAMPLE. For a library behavior bug, inspect package implementation and directly '
        'relevant tests/callers before settling on root cause; docs/examples can provide context but are not enough '
        'to establish implementation behavior. Tests are read-only evidence: never edit tests, change expected '
        'values, or weaken assertions. If evidence points only to docs/examples, keep localizing. Make a minimal '
        'production-code fix, run real targeted pytest, and repair visible implementation failures as needed. '
    ),
}
WHEELS = OUT / 'runtime_wheels'
LIMIT_PAUSE = threading.Event()
PROVIDER_RETRY_AT = None


class ProviderLimitError(RuntimeError):
    """Pause/resume the sweep when the account provider says to retry later."""


def ensure_wheels():
    WHEELS.mkdir(exist_ok=True)
    for source in [PKG / 'wheels', OUT / 'offline_wheels']:
        for wheel in source.glob('*.whl'):
            target = WHEELS / wheel.name
            if not target.exists():
                shutil.copy2(wheel, target)


def dump(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + '.tmp')
    tmp.write_text(json.dumps(obj, indent=2))
    tmp.replace(path)


def _is_json(line):
    try:
        json.loads(line)
        return True
    except json.JSONDecodeError:
        return False


def run(args, **kw):
    return subprocess.run([str(x) for x in args], check=True, **kw)


def docker(*args, **kw):
    return run(['docker', *args], **kw)


class Broker(socketserver.ThreadingMixIn, socketserver.UnixStreamServer):
    daemon_threads = True


def broker(directory, artifacts):
    class Handler(http.server.BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def do_POST(self):
            if self.path != '/v1/responses':
                self.send_error(403)
                return
            raw = self.rfile.read(int(self.headers.get('Content-Length', '0')))
            body = json.loads(raw)
            # Reject built-in internet tools even if a CLI configuration regresses.
            if any(t.get('type', '').startswith(('web_', 'computer')) for t in body.get('tools', [])):
                self.send_error(403, 'Internet tools forbidden')
                return
            ident = uuid.uuid4().hex
            (artifacts / f'{ident}.request.json').write_bytes(raw)
            auth = json.loads((Path.home() / '.codex/auth.json').read_text())['tokens']
            headers = {'Authorization': 'Bearer ' + auth['access_token'],
                       'ChatGPT-Account-Id': auth['account_id'],
                       'Content-Type': 'application/json', 'Accept': 'text/event-stream',
                       'OpenAI-Beta': 'responses=experimental', 'originator': 'codex_cli_rs'}
            conn = http.client.HTTPSConnection('chatgpt.com', timeout=180)
            try:
                conn.request('POST', '/backend-api/codex/responses', raw, headers)
                resp = conn.getresponse()
                if resp.status == 429:
                    retry_after = resp.getheader('Retry-After')
                    (artifacts / f'{ident}.rate_limit.json').write_text(json.dumps({
                        'status': resp.status, 'retry_after': retry_after,
                        'date': resp.getheader('Date'), 'body': resp.read().decode('utf-8', 'replace')[:4000]}))
                    if retry_after:
                        self.send_response(resp.status)
                        self.send_header('Retry-After', retry_after)
                        self.send_header('Content-Type', resp.getheader('Content-Type', 'text/event-stream'))
                        self.end_headers()
                        return
                self.send_response(resp.status)
                self.send_header('Content-Type', resp.getheader('Content-Type', 'text/event-stream'))
                self.send_header('Connection', 'close')
                self.end_headers()
                with (artifacts / f'{ident}.response.sse').open('wb') as log:
                    while chunk := resp.read1(65536):
                        log.write(chunk)
                        log.flush()
                        self.wfile.write(chunk)
                        self.wfile.flush()
            except Exception as exc:
                (artifacts / f'{ident}.error.txt').write_text(repr(exc))
            finally:
                conn.close()
                self.close_connection = True

    srv = Broker(str(directory / 'inference.sock'), Handler)
    os.chmod(directory / 'inference.sock', 0o666)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    return srv


def binary_path():
    entry = Path(shutil.which('codex')).resolve()
    package = entry.parent.parent
    matches = list(package.glob('node_modules/@openai/codex-linux-*/vendor/*/bin/codex'))
    if len(matches) != 1:
        raise RuntimeError(f'Cannot uniquely locate native Codex under {package}')
    return matches[0]


def snapshot(task):
    """Normalize supplied archives to the declared commit, stripping history."""
    dest = OUT / 'snapshots' / (task['instance_id'] + '.tgz')
    if dest.exists():
        return dest
    dest.parent.mkdir(exist_ok=True)
    mirror = ROOT / '.cache/repos' / task['repo'].split('/')[-1]
    if mirror.exists():
        base = task['base_commit']
        def git(*args, cwd=mirror):
            return subprocess.check_output(['git', '-C', str(cwd), *args], text=True).strip()
        assert git('cat-file', '-t', base) == 'commit'
        tree = git('rev-parse', base + '^{tree}')
        with tempfile.TemporaryDirectory(prefix='codex_base_') as td:
            td = Path(td)
            with (td / 'tree.tar').open('wb') as out:
                run(['git', '-C', mirror, 'archive', base], stdout=out)
            clean = td / 'repo'
            clean.mkdir()
            with tarfile.open(td / 'tree.tar') as tf:
                tf.extractall(clean, filter='data')
            git('init', '-q', cwd=clean)
            git('config', 'user.name', 'Teacher baseline', cwd=clean)
            git('config', 'user.email', 'teacher@local', cwd=clean)
            git('add', '-A', cwd=clean)
            git('commit', '-qm', 'snapshot ' + base, cwd=clean)
            assert git('rev-parse', 'HEAD^{tree}', cwd=clean) == tree
            dump(dest.with_suffix('.provenance.json'), {'base_commit': base, 'tree': tree,
                 'clean_head': git('rev-parse', 'HEAD', cwd=clean), 'source': str(mirror)})
            partial = dest.with_suffix('.partial')
            with tarfile.open(partial, 'w:gz') as tf:
                tf.add(clean, arcname='repo')
            partial.replace(dest)
        return dest
    source = PKG / 'snapshots' / f"{task['repo'].split('/')[-1]}_{task['instance_id'].rsplit('_', 1)[-1]}.tgz"
    name = 'codex_base_' + uuid.uuid4().hex[:16]
    script = """
import tarfile,pathlib,subprocess,json
with tarfile.open('/tmp/input.tgz') as t: t.extractall('/tmp/source',filter='data')
roots=list(pathlib.Path('/tmp/source').rglob('.git')); assert len(roots)==1
repo=roots[0].parent
base=__BASE__
def git(*a): return subprocess.check_output(['git','-C',str(repo),*a],text=True).strip()
assert git('cat-file','-t',base)=='commit'
tree=git('rev-parse',base+'^{tree}')
pathlib.Path('/tmp/clean').mkdir()
with open('/tmp/tree.tar','wb') as f: subprocess.run(['git','-C',str(repo),'archive',base],stdout=f,check=True)
with tarfile.open('/tmp/tree.tar') as t: t.extractall('/tmp/clean',filter='data')
repo=pathlib.Path('/tmp/clean')
git('init','-q'); git('add','-A'); git('commit','-qm','snapshot '+base)
assert git('rev-parse','HEAD^{tree}')==tree
with tarfile.open('/tmp/clean.tgz','w:gz') as t: t.add(repo,arcname='repo')
print(json.dumps({'base_commit':base,'tree':tree,'clean_head':git('rev-parse','HEAD')}))
""".replace('__BASE__', repr(task['base_commit']))
    try:
        docker('run', '-d', '--name', name, '--network', 'none', IMAGE, 'sleep', 'infinity', stdout=subprocess.DEVNULL)
        docker('cp', source, f'{name}:/tmp/input.tgz')
        with dest.with_suffix('.provenance.json').open('w') as log:
            docker('exec', name, 'python3', '-c', script, stdout=log, timeout=600)
        partial = dest.with_suffix('.partial')
        docker('cp', f'{name}:/tmp/clean.tgz', partial)
        partial.replace(dest)
        return dest
    finally:
        subprocess.run(['docker', 'rm', '-f', name], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)


def prepare(task, name, directory):
    snap = snapshot(task)
    docker('cp', snap, f'{name}:/tmp/base.tgz')
    docker('cp', PKG / 'sandbox/setup.py', f'{name}:/sandbox/original_setup.py')
    docker('cp', ROOT / 'local_verify/codex_teacher_setup.py', f'{name}:/sandbox/setup.py')
    docker('cp', str(WHEELS) + '/.', f'{name}:/wheels')
    rg = binary_path().parent.parent / 'codex-path/rg'
    docker('cp', rg, f'{name}:/usr/local/bin/rg')
    script = """
import pathlib,tarfile,subprocess,shutil,json
with tarfile.open('/tmp/base.tgz') as t: t.extractall('/tmp/base',filter='data')
repos=list(pathlib.Path('/tmp/base').rglob('.git'))
assert len(repos)==1
for p in repos[0].parent.iterdir(): shutil.move(str(p),'/workspace/'+p.name)
def git(*args): return subprocess.check_output(['git','-C','/workspace',*args],text=True).strip()
expected=__BASE__
head=git('rev-parse','HEAD')
message=git('log','-1','--format=%s')
assert head==expected or message=='snapshot '+expected,(head,message,expected)
assert not git('status','--porcelain')
print(json.dumps({'expected_base_commit':expected,'snapshot_head':head,'snapshot_message':message}))
subprocess.run(['python3','/sandbox/setup.py',__REPO__],cwd='/workspace',check=True)
subprocess.run(['git','-C','/workspace','add','-A'],check=True)
subprocess.run(['git','-C','/workspace','commit','-qm','teacher environment baseline','--allow-empty'],check=True)
shutil.rmtree('/tmp/base'); pathlib.Path('/tmp/base.tgz').unlink(); shutil.rmtree('/sandbox')
""".replace('__BASE__', repr(task['base_commit'])).replace('__REPO__', repr(task['repo']))
    with (directory / 'setup.log').open('w') as log:
        docker('exec', name, 'python3', '-c', script, stdout=log, stderr=subprocess.STDOUT, timeout=2400)


def evaluate(task, directory):
    ev = directory / 'hidden_eval'
    ev.mkdir(exist_ok=True)
    snap = snapshot(task)
    # Deliberately omit gold patch entirely, even from private evaluator input.
    private = {k: task[k] for k in ('instance_id', 'repo', 'base_commit', 'test_patch')}
    (ev / 'task.jsonl').write_text(json.dumps(private) + '\n')
    cmd = ['run', '--rm', '--network', 'none',
           '-v', f'{WHEELS}:/wheels:ro',
           '-v', f'{ev / "task.jsonl"}:/data/tasks.jsonl:ro',
           '-v', f'{PKG / "sandbox/setup.py"}:/sandbox/original_setup.py:ro',
           '-v', f'{ROOT / "local_verify/codex_teacher_setup.py"}:/sandbox/setup.py:ro',
           '-v', f'{snap}:/data/snapshot.tgz:ro',
           '-v', f'{directory / "final.diff"}:/data/patch.diff:ro',
           '-v', f'{ROOT / "local_verify/in_container.py"}:/opt/verify/original_evaluator.py:ro',
           '-v', f'{ROOT / "local_verify/codex_teacher_evaluator.py"}:/opt/verify/codex_teacher_evaluator.py:ro',
           '-v', f'{ev}:/out', IMAGE, 'python3', '/opt/verify/codex_teacher_evaluator.py', task['instance_id']]
    with (ev / 'container.log').open('w') as log:
        p = subprocess.run(['docker', *map(str, cmd)], stdout=log, stderr=subprocess.STDOUT, timeout=2400)
    if not (ev / 'report.json').exists():
        raise RuntimeError(f'Private evaluator produced no report (exit {p.returncode})')
    return json.loads((ev / 'report.json').read_text())


def signals(directory):
    events = []
    for line in (directory / 'trajectory.jsonl').read_text().splitlines():
        try:
            events.append(json.loads(line))
        except json.JSONDecodeError:
            pass  # Retain a partially written last line in the raw log after interruption.
    items = [e['item'] for e in events if e.get('type') == 'item.completed']
    commands = [i for i in items if i.get('type') == 'command_execution']
    tests = [i for i in commands if 'pytest' in i.get('command', '')]
    edits = [i for i in items if i.get('type') == 'file_change']
    # Preserve raw commands and outputs; these are evidence indexes, not substitutes for raw logs.
    tested = [t for t in tests if __import__('re').search(r'\b\d+ passed\b|\b\d+ failed\b|\b\d+ error', t.get('aggregated_output', ''))]
    repair = False
    for i, item in enumerate(items):
        if item in tested and item.get('exit_code') != 0:
            for j in range(i + 1, len(items)):
                if items[j].get('type') == 'file_change' or (items[j].get('type') == 'command_execution' and __import__('re').search(r'apply_patch|write_text|sed -i|cat .*>', items[j].get('command', ''))):
                    if any(t in items[j + 1:] and t.get('exit_code') == 0 for t in tested):
                        repair = True
    tool_calls = []
    for path in (directory / 'inference').glob('*.response.sse'):
        for line in path.read_text(errors='replace').splitlines():
            if not line.startswith('data: '):
                continue
            try:
                event = json.loads(line[6:])
            except json.JSONDecodeError:
                continue
            item = event.get('item', {})
            if event.get('type') == 'response.output_item.done' and item.get('type') in ('function_call', 'custom_tool_call'):
                tool_calls.append(item)
    # Item IDs avoid counting a replayed SSE event twice.
    tool_calls = list({t.get('call_id', t.get('id', str(i))): t for i, t in enumerate(tool_calls)}.values())
    read_commands = [c for c in commands if re.search(r'\b(cat|sed|head|tail|read_file)\b|read_text\(', c['command'])]
    inspected = set()
    for command in read_commands:
        text = command['command']
        for match in re.finditer(r'(?:/workspace/)?(?:[\w.\-]+/)*[\w.\-]+\.(?:py|toml|cfg|ini|txt|md|rst|yaml|yml|json)', text):
            inspected.add(match.group().removeprefix('/workspace/'))
    return {'tool_call_count': len(tool_calls) if tool_calls else len(commands) + len(edits),
            'tool_calls': tool_calls, 'commands': commands,
            'files_inspected': sorted(inspected), 'file_inspection_evidence': read_commands,
            'files_inspected_index_method': 'Paths in completed read commands; complete evidence remains in raw tools and outputs',
            'edits': edits, 'pytest_commands_results': tests, 'real_pytest': bool(tested),
            'pytest_failure_repair_success': repair,
            'final_submission_occurred': any(i.get('type') == 'agent_message' for i in items) and any(e.get('type') == 'turn.completed' for e in events),
            'submit_patch_occurred': False}


def competition_tool_audit(directory, final_patch, evaluation, *, task_id, attempt_id,
                           snapshot_fingerprint, checkpoint_sha256, system_prompt,
                           problem_statement, snapshot_valid, baseline_result='FAIL'):
    """Fail-closed audit and direct SFT serialization of competition-MCP calls."""
    allowed = {'run_command', 'read_file', 'edit_file', 'write_file', 'get_status', 'submit_patch'}
    required = {
        'run_command': {'command': str},
        'read_file': {'filepath': str},
        'edit_file': {'filepath': str, 'old_string': str, 'new_string': str},
        'write_file': {'filepath': str, 'content': str},
        'get_status': {}, 'submit_patch': {},
    }
    optional = {
        'run_command': {},
        'read_file': {'start_line': int, 'end_line': int},
        'edit_file': {'allow_multiple': bool},
        'write_file': {}, 'get_status': {}, 'submit_patch': {},
    }
    log_path = directory / 'competition_tool_events.jsonl'
    events = []
    if log_path.is_file():
        for line in log_path.read_text(errors='replace').splitlines():
            if line.strip():
                try: events.append(json.loads(line))
                except json.JSONDecodeError: events.append({'invalid_json': True})
    issues = []
    for index, event in enumerate(events):
        name, args = event.get('name'), event.get('arguments')
        if event.get('invalid_json') or name not in allowed or not isinstance(args, dict):
            issues.append(f'event_{index}: malformed or unsupported event')
            continue
        permitted = set(required[name]) | set(optional[name])
        if set(args) - permitted: issues.append(f'event_{index}: unknown args {sorted(set(args)-permitted)}')
        missing = set(required[name]) - set(args)
        if missing: issues.append(f'event_{index}: missing args {sorted(missing)}')
        for key, value in args.items():
            expected = required[name].get(key, optional[name].get(key))
            if expected is None or (expected is int and isinstance(value, bool)) or not isinstance(value, expected):
                issues.append(f'event_{index}: invalid type for {key}')
        if name == 'edit_file' and not args.get('old_string'):
            issues.append(f'event_{index}: empty old_string')
        if name == 'run_command' and not str(args.get('command', '')).strip():
            issues.append(f'event_{index}: empty command')
        if event.get('sequence') != index + 1:
            issues.append(f'event_{index}: non-contiguous sequence')
    schema_issues = list(issues)
    # The Codex code-mode `exec` wrapper is accepted only as a transparent
    # carrier for calls to the competition MCP server. Any other nested tool
    # reference is rejected. The MCP server log is the authoritative action log.
    wrapper_exec_calls = []
    unsupported_model_calls = []
    model_mcp_refs = []
    for sse in sorted((directory / 'inference').glob('*.response.sse')):
        for line in sse.read_text(errors='replace').splitlines():
            if not line.startswith('data: '): continue
            try: frame = json.loads(line[6:])
            except json.JSONDecodeError: continue
            item = frame.get('item') or {}
            if frame.get('type') != 'response.output_item.done' or item.get('type') not in {'function_call', 'custom_tool_call', 'mcp_call'}:
                continue
            tool_name = str(item.get('name') or item.get('server_name') or '')
            if item.get('type') == 'custom_tool_call' and tool_name == 'exec':
                source = str(item.get('input') or '')
                refs = __import__('re').findall(r'\btools\.([A-Za-z_][A-Za-z0-9_]*)', source)
                wrapper_exec_calls.append({'source_sha256': hashlib.sha256(source.encode()).hexdigest(),
                                           'tool_refs': refs})
                catalog_only = (not refs and 'ALL_TOOLS.filter(' in source and 'text(' in source
                                and not any(token in source for token in
                                            ('fetch(', 'process.', 'require(', 'exec_command', 'apply_patch')))
                if (not refs and not catalog_only) or any(not (ref.startswith('mcp__competition__') and
                                        ref.removeprefix('mcp__competition__') in allowed)
                                   for ref in refs):
                    unsupported_model_calls.append({'tool': 'exec', 'nested_refs': refs})
                else:
                    model_mcp_refs.extend(ref.removeprefix('mcp__competition__') for ref in refs)
            elif 'competition' in tool_name and any(tool_name.endswith(t) for t in allowed):
                model_mcp_refs.append(next(t for t in allowed if tool_name.endswith(t)))
            else:
                unsupported_model_calls.append(tool_name or item.get('type'))
    cli_mcp_events = []
    raw_cli = directory / 'trajectory.jsonl'
    if raw_cli.is_file():
        for line in raw_cli.read_text(errors='replace').splitlines():
            try: frame = json.loads(line)
            except json.JSONDecodeError: continue
            item = frame.get('item') or {}
            if frame.get('type') == 'item.completed' and item.get('type') == 'mcp_tool_call':
                cli_mcp_events.append(item)
    cli_mcp_names = [e.get('tool') for e in cli_mcp_events if e.get('server') == 'competition']
    logged_names = [e.get('name') for e in events]
    cli_log_match = (len(cli_mcp_events) == len(events) and cli_mcp_names == logged_names
                     and all(e.get('server') == 'competition' for e in cli_mcp_events))
    if cli_log_match:
        for i, (cli_event, log_event) in enumerate(zip(cli_mcp_events, events)):
            result_content = ((cli_event.get('result') or {}).get('content') or [])
            try:
                observed = json.loads(result_content[0].get('text', '')) if result_content else None
            except json.JSONDecodeError:
                observed = None
            if cli_event.get('arguments') != log_event.get('arguments') or observed != log_event.get('result'):
                cli_log_match = False
                issues.append(f'MCP event {i} arguments/result differ from Codex-visible observation')
                break
    submit_indexes = [i for i, e in enumerate(events) if e.get('name') == 'submit_patch']
    edit_indexes = [i for i, e in enumerate(events) if e.get('name') in {'edit_file', 'write_file'}]
    read_before_edit = bool(edit_indexes) and any(
        e.get('name') == 'read_file' and i < edit_indexes[0]
        for i, e in enumerate(events))
    submitted_path = directory / 'competition_submit.diff'
    submit_meta_path = directory / 'competition_submit.json'
    submitted = json.loads(submit_meta_path.read_text()) if submit_meta_path.is_file() else {}
    final_bytes = final_patch.read_bytes() if final_patch.is_file() else b''
    submitted_bytes = submitted_path.read_bytes() if submitted_path.is_file() else b''
    evaluated_path = directory / 'hidden_eval' / 'agent_patch.diff'
    evaluated_bytes = evaluated_path.read_bytes() if evaluated_path.is_file() else b''
    digest = lambda b: hashlib.sha256(b).hexdigest()
    same_submitted_final = bool(submit_indexes) and submitted_bytes == final_bytes and submitted.get('patch_sha256') == digest(final_bytes)
    same_final_evaluated = bool(evaluated_bytes) and evaluated_bytes == final_bytes
    evaluator_pass = bool((evaluation or {}).get('resolved'))
    pytest_events = [e for e in events if e.get('name') == 'run_command'
                     and 'pytest' in str((e.get('arguments') or {}).get('command', '')).lower()]
    test_summaries = [str(e.get('result', {}).get('output', '')) for e in pytest_events
                      if __import__('re').search(r'\d+ (?:passed|failed|error)', str(e.get('result', {}).get('output', '')))]
    real_test = bool(test_summaries)
    test_records = []
    for event in pytest_events:
        output = str(event.get('result', {}).get('output', ''))
        summaries = [line.strip() for line in output.splitlines()
                     if __import__('re').search(r'\d+ (?:passed|failed|errors?)', line)]
        summary = summaries[-1] if summaries else ''
        def count_matches(pattern):
            return sum(int(x) for x in __import__('re').findall(pattern, summary))
        test_records.append({'exit_code': event.get('result', {}).get('exit_code'),
                             'passed': count_matches(r'(\d+) passed'),
                             'failed': count_matches(r'(\d+) failed'),
                             'errors': count_matches(r'(\d+) errors?'),
                             'known_httpbin_fixture_recursion': "recursive dependency involving fixture 'httpbin' detected" in output,
                             'summary': summary})
    local_test_pass = any(r['exit_code'] == 0 and r['passed'] > 0 and r['failed'] == 0 and r['errors'] == 0
                          for r in test_records)
    unrepaired_test_failure = any(r['failed'] > 0 for r in test_records) and not local_test_pass
    known_fixture_only_errors = (any(r['known_httpbin_fixture_recursion'] for r in test_records)
                                 and sum(r['passed'] for r in test_records) > 0
                                 and not any(r['failed'] > 0 for r in test_records))
    test_quality_valid = real_test and not unrepaired_test_failure and (local_test_pass or known_fixture_only_errors)
    schema_valid = not schema_issues
    causal_valid = read_before_edit and bool(edit_indexes) and submit_indexes == [len(events)-1]
    no_unsupported_tools = not unsupported_model_calls and cli_log_match and bool(wrapper_exec_calls)
    submit_result = events[submit_indexes[0]].get('result', {}) if len(submit_indexes) == 1 else {}
    patch_provenance_valid = (same_submitted_final and same_final_evaluated
                              and submit_result.get('task_git_root') == '/workspace')
    valid = (schema_valid and causal_valid and no_unsupported_tools and snapshot_valid
             and baseline_result == 'FAIL' and len(submit_indexes) == 1
             and patch_provenance_valid and evaluator_pass and test_quality_valid
             and bool(final_bytes))
    if not read_before_edit: issues.append('no read_file before first edit')
    if submit_indexes != [len(events)-1]: issues.append('submit_patch missing, repeated, or not last MCP tool')
    if unsupported_model_calls: issues.append(f'unmapped native tool calls: {unsupported_model_calls}')
    if not cli_log_match: issues.append('Codex MCP event stream does not match authoritative server call log')
    if not same_submitted_final: issues.append('captured submit_patch differs from final patch')
    if not same_final_evaluated: issues.append('final patch bytes differ from evaluator input')
    if not evaluator_pass: issues.append('private evaluator did not PASS')
    if not real_test: issues.append('no pytest invocation in trajectory')
    if real_test and not test_quality_valid: issues.append('unrepaired local pytest failure or unsupported test infrastructure error')
    if not final_bytes: issues.append('empty final patch')
    if not snapshot_valid: issues.append('exact task snapshot provenance invalid')
    if baseline_result != 'FAIL': issues.append('baseline task is not a verified FAIL')
    if not patch_provenance_valid: issues.append('patch is not bound to task-local Git submit and evaluator')
    if valid:
        messages = [{'role': 'system', 'content': system_prompt},
                    {'role': 'user', 'content': problem_statement}]
        for i, event in enumerate(events, 1):
            call_id = f"competition_call_{i}"
            name = event['name']; args = event['arguments']
            messages.append({'role': 'assistant', 'content': '', 'tool_calls': [{
                'id': call_id, 'type': 'function',
                'function': {'name': name, 'arguments': args}}]})
            messages.append({'role': 'tool', 'name': name, 'tool_call_id': call_id,
                             'content': json.dumps(event.get('result'), ensure_ascii=False)})
        record = {
            'task_id': task_id,
            'messages': messages,
            'provenance': {'training_kind': 'acquisition', 'task_split': 'DEVELOPMENT',
                'attempt_id': attempt_id, 'evaluator_attempt_id': attempt_id,
                'snapshot_fingerprint': snapshot_fingerprint, 'checkpoint_sha256': checkpoint_sha256,
                'trajectory_path': str(log_path), 'trajectory_sha256': digest(log_path.read_bytes()),
                'final_patch_sha256': digest(final_bytes),
                'evaluator_patch_sha256': digest(evaluated_bytes), 'evaluator_result': 'PASS',
                'baseline_result': baseline_result, 'tool_schema_valid': schema_valid, 'causal_valid': causal_valid,
                'local_test_quality_valid': test_quality_valid,
                'patch_provenance_valid': patch_provenance_valid, 'submit_patch_present': len(submit_indexes) == 1,
                'gold_exposed': False, 'oracle_assisted': False, 'malformed_tool_calls': 0,
                'training_eligible': valid, 'teacher_model': MODEL,
                'teacher_experiment_id': json.loads((OUT / 'manifest.json').read_text())['experiment_id'],
                'teacher_runner_sha256': hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                'mcp_server_sha256': hashlib.sha256((ROOT / 'local_verify/codex_competition_mcp.py').read_bytes()).hexdigest(),
                'evaluator_version': EVALUATOR_VERSION,
                'serialized_messages_sha256': hashlib.sha256(json.dumps(messages, ensure_ascii=False, sort_keys=True).encode()).hexdigest()}
        }
        # Preserve a direct competition-schema serialization beside the immutable
        # raw MCP, Codex, patch, and evaluator evidence.
        (directory / 'gemma_sft_candidate.json').write_text(json.dumps(record, ensure_ascii=False, indent=2) + '\n')
    counts = {name: sum(e.get('name') == name for e in events) for name in allowed}
    return {'tool_event_count': len(events), 'schema_valid': schema_valid,
            'schema_issues': schema_issues, 'audit_issues': issues, 'causal_valid': causal_valid,
            'real_test_invoked': real_test, 'local_test_pass': local_test_pass,
            'local_test_records': test_records, 'local_test_quality_valid': test_quality_valid,
            'local_test_summary_count': len(test_summaries), 'submit_patch_count': len(submit_indexes),
            'same_submitted_and_final_patch': same_submitted_final,
            'same_final_and_evaluator_patch': same_final_evaluated,
            'private_evaluator_pass': evaluator_pass,
            'code_mode_wrapper_calls': wrapper_exec_calls,
            'cli_mcp_event_count': len(cli_mcp_events),
            'cli_server_log_sequence_match': cli_log_match,
            'unmapped_native_tool_calls': unsupported_model_calls,
            'exact_snapshot_provenance_valid': snapshot_valid,
            'baseline_result': baseline_result,
            'patch_provenance_valid': patch_provenance_valid,
            'provisional_sft_trajectory_created': bool(valid),
            'training_eligible': bool(valid), 'tool_counts': counts}


def attempt(task, number, timeout):
    directory = OUT / task['instance_id'] / f'attempt_{number}'
    directory.mkdir(parents=True, exist_ok=False)
    name = 'codex_teacher_' + uuid.uuid4().hex[:16]
    dump(directory / 'status.json', {'state': 'started', 'started_at': time.time(), 'container': name})
    started = time.monotonic()
    # Keep sockets under the workspace: snap-packaged Docker has a private /tmp.
    with tempfile.TemporaryDirectory(prefix='.broker_', dir=OUT) as temp:
        sockdir = Path(temp)
        sockdir.chmod(0o755)
        artifacts = directory / 'inference'
        artifacts.mkdir()
        srv = broker(sockdir, artifacts)
        try:
            docker('run', '-d', '--name', name, '--network', 'none', '--cap-drop', 'ALL',
                   '--security-opt', 'no-new-privileges',
                   '-v', f'{binary_path()}:/usr/local/bin/codex:ro',
                   '-v', f'{binary_path().parent / "codex-code-mode-host"}:/usr/local/bin/codex-code-mode-host:ro',
                   '-v', f'{sockdir}:/broker:ro', IMAGE, 'sleep', 'infinity', stdout=subprocess.DEVNULL)
            prepare(task, name, directory)
            docker('cp', ROOT / 'local_verify/codex_teacher_relay.py', f'{name}:/tmp/relay.py')
            if COMPETITION_MCP:
                docker('cp', ROOT / 'local_verify/codex_competition_mcp.py', f'{name}:/tmp/gemma_competition_mcp.py')
            docker('exec', '-d', name, 'python3', '/tmp/relay.py')
            config = '''model = "gpt-6.1-sol"
model_provider = "blind_broker"
model_reasoning_effort = "high"
web_search = "disabled"
[features]
code_mode = false
responses_websockets = false
responses_websockets_v2 = false
[model_providers.blind_broker]
name = "Inference only"
base_url = "http://127.0.0.1:8765/v1"
wire_api = "responses"
requires_openai_auth = false
supports_websockets = false
'''
            if COMPETITION_MCP:
                config += '''
[mcp_servers.competition]
command = "python3"
args = ["/tmp/gemma_competition_mcp.py"]
enabled = true
enabled_tools = ["run_command", "read_file", "edit_file", "write_file", "get_status", "submit_patch"]
startup_timeout_sec = 30
tool_timeout_sec = 300
[mcp_servers.competition.env]
COMPETITION_MCP_LOG = "/tmp/competition_tool_events.jsonl"
'''
            cfg = sockdir / 'config.toml'
            cfg.write_text(config)
            docker('exec', name, 'mkdir', '-p', '/opt/codex_home')
            docker('cp', cfg, f'{name}:/opt/codex_home/config.toml')
            # Fail early if the inference-only channel is not reachable.
            probe = "import urllib.request; r=urllib.request.Request('http://127.0.0.1:8765/health');\ntry: urllib.request.urlopen(r)\nexcept urllib.error.HTTPError as e: assert e.code==501"
            docker('exec', name, 'python3', '-c', probe)
            if COMPETITION_MCP:
                instructions = (
                    'Gemma baseline system instructions follow exactly. Apply them to the task, with the MCP tool restriction below.\n\n'
                    + (BASELINE_SYSTEM_PROMPT or '') + '\n\n'
                    'Solve the issue using ONLY the competition MCP tools exposed by the "competition" server: '
                    'run_command, read_file, edit_file, write_file, get_status, submit_patch. '
                    'Do not use Codex native exec, shell, patch, or file-change tools. If you use any other tool, '
                    'the attempt will be rejected. Use exact filepath fields, inspect source before editing, do not '
                    'edit tests or benchmark/evaluator files, run a focused real pytest, and call submit_patch exactly '
                    'once as your last tool action. Then give a short final response. Never use web/internet or gold/oracle information. '
                    + PROMPT_PROFILES[PROMPT_PROFILE]
                )
            else:
                instructions = (
                    'Fix the issue in the target repository using repository inspection, search, edits, shell, and tests. '
                    + PROMPT_PROFILES[PROMPT_PROFILE] +
                    'Finish by leaving the final patch in the working tree and '
                    'giving a final response summarizing the fix and tests; this is the expected final submission. '
                    'Do not use internet or web tools. '
                )
            prompt = (instructions + '\n\nTarget repository: ' + task['repo'] +
                      '\n\nProblem statement:\n' + task['problem_statement'])
            (directory / 'solver_prompt.txt').write_text(prompt)
            solver_start = time.monotonic()
            dump(directory / 'status.json', {'state': 'solver_running', 'solver_started_at': time.time(), 'container': name})
            with (directory / 'trajectory.jsonl').open('w') as trajectory, (directory / 'stderr.log').open('w') as err:
                try:
                    p = subprocess.run(['docker', 'exec', '-i', '-e', 'CODEX_HOME=/opt/codex_home', name,
                                        'codex', 'exec', '--ignore-rules', '--ephemeral', '--json',
                                        '--dangerously-bypass-approvals-and-sandbox', '-C', '/workspace', '-'],
                                       input=prompt, text=True, stdout=trajectory, stderr=err, timeout=timeout)
                    exit_code = p.returncode
                except subprocess.TimeoutExpired:
                    # Stop the solver process tree, keep its filesystem for patch recovery.
                    docker('stop', '--time', '2', name, stdout=subprocess.DEVNULL)
                    raise RuntimeError('Solver timeout; restart will recover and evaluate the partial attempt')
            runtime = time.monotonic() - solver_start
            dump(directory / 'status.json', {'state': 'solver_ended', 'runtime_seconds': runtime,
                 'solver_exit_code': exit_code, 'container': name})
            if COMPETITION_MCP:
                for remote, local in [
                    ('/tmp/competition_tool_events.jsonl', directory / 'competition_tool_events.jsonl'),
                    ('/tmp/competition_submit.diff', directory / 'competition_submit.diff'),
                    ('/tmp/competition_submit.json', directory / 'competition_submit.json'),
                ]:
                    copied = subprocess.run(['docker', 'cp', f'{name}:{remote}', str(local)],
                                             stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
                    if copied.returncode != 0 and local.exists():
                        local.unlink()
            with (directory / 'final.diff').open('w') as diff:
                docker('exec', name, 'sh', '-c', 'cd /workspace && git add -N . && git diff --binary HEAD', stdout=diff)
            # No hidden information is made available until the entire solver container is removed.
            docker('rm', '-f', name, stdout=subprocess.DEVNULL)
            sig = signals(directory)
            events_text = (directory / 'trajectory.jsonl').read_text(errors='replace')
            terminal_success = any(
                json.loads(line).get('type') == 'turn.completed'
                for line in events_text.splitlines()
                if line.startswith('{') and _is_json(line)
            )
            provider_throttle = ('exceeded retry limit, last status: 429' in events_text or
                                 'You’ve hit your usage limit' in events_text or
                                 'Selected model is at capacity' in events_text)
            if not terminal_success and provider_throttle:
                global PROVIDER_RETRY_AT
                match = re.search(r'try again at (\d{1,2}:\d{2} [AP]M)', events_text, re.I)
                local_now = datetime.now(ZoneInfo('America/New_York'))
                if match:
                    parsed = datetime.strptime(match.group(1).upper(), '%I:%M %p').time()
                    retry_at = local_now.replace(hour=parsed.hour, minute=parsed.minute, second=0, microsecond=0)
                    if retry_at <= local_now:
                        retry_at += timedelta(days=1)
                elif 'Selected model is at capacity' in events_text:
                    retry_at = local_now + timedelta(minutes=5)
                else:
                    retry_at = local_now + timedelta(minutes=5)
                if PROVIDER_RETRY_AT is None or retry_at > PROVIDER_RETRY_AT:
                    PROVIDER_RETRY_AT = retry_at
                raise ProviderLimitError('Codex provider usage limit; resume after the indicated reset')
            if 'failed to spawn code-mode host' in (directory / 'stderr.log').read_text():
                raise RuntimeError('Tool host unavailable; infrastructure failure, not a solver attempt')
            if exit_code != 0 and not sig['commands']:
                if provider_throttle:
                    raise ProviderLimitError('Codex provider rate limit; retry this unstarted attempt after quota recovery')
                raise RuntimeError(f'Codex inference/initialization failed (exit {exit_code}); sweep halted')
            evaluation = evaluate(task, directory)
            changed = bool((directory / 'final.diff').read_text().strip())
            eligible = changed and sig['real_pytest'] and evaluation.get('resolved', False)
            mcp_audit = None
            if COMPETITION_MCP:
                pre_manifest = json.loads((OUT / 'manifest.json').read_text())
                pre_snapshot = pre_manifest['task_snapshots'][task['instance_id']]
                mcp_audit = competition_tool_audit(
                    directory, directory / 'final.diff', evaluation,
                    task_id=task['instance_id'],
                    attempt_id=f'{EXPERIMENT_ID}:{task["instance_id"]}:{number}',
                    snapshot_fingerprint=pre_snapshot['snapshot_sha256'],
                    checkpoint_sha256=pre_manifest['baseline_adapter_sha256'],
                    system_prompt=BASELINE_SYSTEM_PROMPT or '',
                    problem_statement=task['problem_statement'],
                    snapshot_valid=pre_snapshot.get('snapshot_provenance_valid') is True,
                    baseline_result=pre_manifest['baseline_outcomes'][task['instance_id']])
                sig['real_pytest'] = mcp_audit['real_test_invoked']
                sig['submit_patch_occurred'] = mcp_audit['submit_patch_count'] == 1
                mcp_events = [json.loads(x) for x in (directory / 'competition_tool_events.jsonl').read_text().splitlines() if x.strip()] if (directory / 'competition_tool_events.jsonl').is_file() else []
                sig['tool_call_count'] = len(mcp_events)
                sig['commands'] = [{'type': 'command_execution', 'command': e.get('arguments', {}).get('command'),
                                    'exit_code': e.get('result', {}).get('exit_code'),
                                    'aggregated_output': e.get('result', {}).get('output', '')}
                                   for e in mcp_events if e.get('name') == 'run_command']
                sig['edits'] = [{'type': 'file_change', 'tool': e.get('name'),
                                 'filepath': e.get('arguments', {}).get('filepath'),
                                 'result': e.get('result')}
                                for e in mcp_events if e.get('name') in {'edit_file', 'write_file'}]
                sig['pytest_commands_results'] = [e for e in sig['commands'] if 'pytest' in str(e.get('command', '')).lower()]
                eligible = bool(mcp_audit['provisional_sft_trajectory_created'])
            metadata = {'experiment_id': EXPERIMENT_ID,
                        'attempt_id': f'{EXPERIMENT_ID}:{task["instance_id"]}:{number}',
                        'task_id': task['instance_id'], 'attempt': number, 'repo': task['repo'],
                        'evaluator_version': EVALUATOR_VERSION,
                        'runner_sha256': hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                        'base_commit': task['base_commit'], 'model': MODEL, 'solver_exit_code': exit_code,
                        'runtime_seconds': runtime, 'total_runtime_seconds': time.monotonic() - started,
                        'no_forbidden_information': True, 'no_web': True, 'real_edit': changed,
                        'solution_eligible': eligible,
                        'end_to_end_eligible': eligible and sig['final_submission_occurred'],
                        'resolved': evaluation.get('resolved', False), **sig,
                        'competition_tool_audit': mcp_audit,
                        'tool_protocol': 'Gemma competition schema via MCP' if COMPETITION_MCP else 'Codex native'}
            dump(directory / 'metadata.json', metadata)
            dump(directory / 'status.json', {'state': 'complete'})
            return metadata
        except BaseException:
            # Harvest a partial patch before cleanup on timeout or coordinator interruption.
            if (directory / 'trajectory.jsonl').exists() and not (directory / 'final.diff').exists():
                subprocess.run(['docker', 'stop', '--time', '2', name], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
                with tempfile.TemporaryDirectory(prefix='codex_partial_') as td:
                    cp = subprocess.run(['docker', 'cp', f'{name}:/workspace', td], capture_output=True)
                    if cp.returncode == 0:
                        repo = Path(td) / 'workspace'
                        run(['git', '-C', repo, 'add', '-N', '.'])
                        with (directory / 'final.diff').open('w') as diff:
                            run(['git', '-C', repo, 'diff', '--binary', 'HEAD'], stdout=diff)
            raise
        finally:
            srv.shutdown()
            subprocess.run(['docker', 'rm', '-f', name], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)


def recover(task, directory, number):
    """Never resume solver context: finalize/evaluate an ended attempt separately."""
    state = json.loads((directory / 'status.json').read_text())
    name = state.get('container')
    if not (directory / 'final.diff').exists() and name:
        # If the coordinator was interrupted, terminate the old solver first.
        subprocess.run(['docker', 'stop', '--time', '2', name], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        with tempfile.TemporaryDirectory(prefix='codex_recover_') as td:
            cp = subprocess.run(['docker', 'cp', f'{name}:/workspace', td], capture_output=True)
            if cp.returncode == 0:
                repo = Path(td) / 'workspace'
                run(['git', '-C', repo, 'add', '-N', '.'])
                with (directory / 'final.diff').open('w') as out:
                    run(['git', '-C', repo, 'diff', '--binary', 'HEAD'], stdout=out)
        subprocess.run(['docker', 'rm', '-f', name], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    if not (directory / 'final.diff').exists():
        (directory / 'final.diff').write_text('')
    sig = signals(directory)
    evaluation = evaluate(task, directory)
    changed = bool((directory / 'final.diff').read_text().strip())
    eligible = changed and sig['real_pytest'] and evaluation.get('resolved', False)
    runtime = state.get('runtime_seconds', max(0, time.time() - state.get('solver_started_at', time.time())))
    metadata = {'task_id': task['instance_id'], 'attempt': number, 'repo': task['repo'],
                'evaluator_version': EVALUATOR_VERSION,
                'base_commit': task['base_commit'], 'model': MODEL,
                'runtime_seconds': runtime, 'runtime_is_upper_bound': 'runtime_seconds' not in state,
                'solver_exit_code': state.get('solver_exit_code'), 'recovered_after_interruption': True,
                'no_forbidden_information': True, 'no_web': True, 'real_edit': changed,
                'solution_eligible': eligible, 'end_to_end_eligible': eligible and sig['final_submission_occurred'],
                'resolved': evaluation.get('resolved', False), **sig}
    dump(directory / 'metadata.json', metadata)
    dump(directory / 'status.json', {'state': 'complete'})
    return metadata


def rows(path):
    result = {}
    if path.exists():
        for line in path.read_text().splitlines():
            if line.strip():
                row = json.loads(line)
                result[row['instance_id']] = row
    return result


def report(ids):
    attempts = []
    by_task = {}
    for iid in ids:
        aa = []
        for path in sorted((OUT / iid).glob('attempt_*/metadata.json')):
            aa.append(json.loads(path.read_text()))
        by_task[iid] = aa
        attempts.extend(aa)
    solved = {i for i, aa in by_task.items() if any(a['resolved'] for a in aa)}
    attempted = {i for i, aa in by_task.items() if aa}
    success = [a for a in attempts if a['resolved']]
    result = {'eligible_development_tasks': len(ids), 'development_tasks_attempted': len(attempted),
              'total_solved': len(solved), 'total_unresolved': len(attempted - solved),
              'total_attempts': len(attempts), 'pending_tasks': sorted(set(ids) - attempted),
              'unresolved_tasks': sorted(attempted - solved),
              'codex_teacher_solve_rate': len(solved) / len(attempted) if attempted else None,
              'solution_eligible_trajectories': sum(a['solution_eligible'] for a in attempts),
              'end_to_end_eligible_trajectories': sum(a['end_to_end_eligible'] for a in attempts),
              'pytest_failure_repair_success': sum(a['pytest_failure_repair_success'] for a in success)}
    for n in (1, 2, 3):
        if LIMIT_PAUSE.is_set():
            return iid
        count = sum(any(a['resolved'] and a['attempt'] <= n for a in aa) for aa in by_task.values())
        result[f'solve@{n}'] = {'solved': count, 'denominator': len(ids), 'rate': count / len(ids)}
    for field in ('runtime_seconds', 'tool_call_count'):
        values = [a[field] for a in success]
        result[field] = {'average': statistics.mean(values) if values else None,
                         'median': statistics.median(values) if values else None}
    result['by_repository'] = {}
    for repo in sorted({i.rsplit('_', 1)[0] for i in ids}):
        pool = {i for i in ids if i.startswith(repo + '_')}
        result['by_repository'][repo] = {'eligible': len(pool), 'attempted': len(pool & attempted),
                                        'solved': len(pool & solved), 'unresolved': sorted(pool & (attempted - solved))}
    result['comparisons'] = {}
    for label, path in [('frozen_gemma_dev', ROOT / 'results/v101_base_dev/summary.jsonl'),
                        ('submission_2', ROOT / 'results/agent_eval_r2/summary.jsonl')]:
        baseline = rows(path)
        common = attempted & baseline.keys()
        result['comparisons'][label] = {'source': str(path.relative_to(ROOT)), 'common_tasks': len(common),
            'both_solved': sorted(i for i in common if baseline[i]['resolved'] and i in solved),
            'teacher_wins': sorted(i for i in common if not baseline[i]['resolved'] and i in solved),
            'both_failed': sorted(i for i in common if not baseline[i]['resolved'] and i not in solved),
            'gemma_only': sorted(i for i in common if baseline[i]['resolved'] and i not in solved),
            'missing_baseline': sorted(attempted - baseline.keys())}
    qwen = {}
    for path in (ROOT / 'results/qwen_teacher_clean').glob('*/attempt_*/summary.jsonl'):
        for iid, row in rows(path).items():
            qwen[iid] = qwen.get(iid, False) or bool(row.get('resolved'))
    common = attempted & qwen.keys()
    result['comparisons']['qwen_clean'] = {'common_tasks': len(common),
        'both_solved': sorted(i for i in common if qwen[i] and i in solved),
        'codex_only': sorted(i for i in common if not qwen[i] and i in solved),
        'qwen_only': sorted(i for i in common if qwen[i] and i not in solved),
        'both_failed': sorted(i for i in common if not qwen[i] and i not in solved),
        'missing_baseline': sorted(attempted - qwen.keys())}
    result['comparison_notes'] = 'Read-only historical outcomes on common development task IDs; no frozen baseline or Qwen reruns or edits. Teacher uses exact-base archives and corrected offline core dependency resolution.'
    result['evaluation_version'] = EVALUATOR_VERSION
    result['infrastructure_startup_failures'] = len(list((OUT / 'infrastructure_failures').glob('*')))
    result['complete'] = all(any(a['resolved'] for a in aa) or len(aa) == 3 for aa in by_task.values())
    result['training_candidates'] = {}
    for iid, aa in by_task.items():
        eligible = [a for a in aa if a['solution_eligible']]
        if eligible:
            # Evidence and actual test success precede patch size and efficiency.
            def rank(a):
                return (-len(a.get('files_inspected', [])),
                        -sum(t.get('exit_code') == 0 for t in a['pytest_commands_results']),
                        (OUT / iid / f"attempt_{a['attempt']}" / 'final.diff').stat().st_size,
                        a['tool_call_count'], a['runtime_seconds'])
            best = min(eligible, key=rank)
            result['training_candidates'][iid] = f"{iid}/attempt_{best['attempt']}"
    for comparison in result['comparisons'].values():
        comparison['counts'] = {k: len(v) for k, v in comparison.items() if isinstance(v, list)}
    dump(OUT / 'report.json', result)
    lines = ['# Codex teacher development sweep', '',
             f"Status: {'complete' if result['complete'] else 'in progress'}. {len(attempted)}/{len(ids)} development tasks attempted.", '',
             '| Metric | Value |', '|---|---|',
             f'| Total solved | {len(solved)} |', f'| Unresolved so far | {len(attempted - solved)} |',
             f'| Total attempts | {len(attempts)} |',
             f"| Solution eligible trajectories | {result['solution_eligible_trajectories']} |",
             f"| End-to-end eligible trajectories | {result['end_to_end_eligible_trajectories']} |"]
    for n in (1, 2, 3):
        s = result[f'solve@{n}']
        lines.append(f"| solve@{n} | {s['solved']}/{s['denominator']} ({s['rate']:.1%}) |")
    lines += ['', 'Solve@k uses the full eligible development denominator; values are provisional until complete.', '',
              'The expected CLI submission is a completed final response with the patch left in the working tree. Actual submit_patch calls are recorded separately.', '',
              result['comparison_notes'], '', '## Full report', '', '```json', json.dumps(result, indent=2), '```', '']
    (OUT / 'report.md').write_text('\n'.join(lines))
    return result


def verify_snapshot_entry(entry):
    """Verify archive bytes and its embedded task-local Git tree against base commit."""
    archive = Path(entry['snapshot_path'])
    provenance_path = archive.with_suffix('.provenance.json')
    if not archive.is_file() or not provenance_path.is_file():
        return False, None
    provenance = json.loads(provenance_path.read_text())
    archive_sha = hashlib.sha256(archive.read_bytes()).hexdigest()
    if archive_sha != entry['snapshot_sha256'] or provenance.get('base_commit') != entry['base_commit']:
        return False, None
    try:
        with tempfile.TemporaryDirectory(prefix='snapshot_audit_') as td:
            with tarfile.open(archive, 'r:gz') as tf:
                tf.extractall(td, filter='data')
            repo = Path(td) / 'repo'
            snapshot_tree = subprocess.check_output(['git', '-C', str(repo), 'rev-parse', 'HEAD^{tree}'], text=True).strip()
        source_tree = subprocess.check_output(['git', '-C', provenance['source'], 'rev-parse',
                                               entry['base_commit'] + '^{tree}'], text=True).strip()
    except Exception:
        return False, None
    valid = snapshot_tree == provenance.get('tree') == source_tree
    return valid, snapshot_tree


def export_dataset(summary):
    """Export visible solver records only; never copy private hidden-evaluator input."""
    dataset = OUT / 'dataset'
    dataset.mkdir(exist_ok=True)
    all_path = dataset / 'verified_trajectories.jsonl'
    best_path = dataset / 'selected_trajectories.jsonl'
    with all_path.with_suffix('.tmp').open('w') as all_out, best_path.with_suffix('.tmp').open('w') as best_out:
        for iid in sorted(summary['training_candidates']):
            for path in sorted((OUT / iid).glob('attempt_*/metadata.json')):
                meta = json.loads(path.read_text())
                if not meta['solution_eligible']:
                    continue
                directory = path.parent
                relative = str(directory.relative_to(OUT))
                record = {'task_id': iid, 'attempt': meta['attempt'], 'source': relative,
                          'solution_eligible': True, 'end_to_end_eligible': meta['end_to_end_eligible'],
                          'private_evaluation_resolved': True,
                          'solver_prompt': (directory / 'solver_prompt.txt').read_text(),
                          'trajectory_events': [json.loads(s) for s in (directory / 'trajectory.jsonl').read_text().splitlines() if s.strip()],
                          'tool_calls': meta['tool_calls'], 'files_inspected': meta['files_inspected'],
                          'commands': meta['commands'], 'edits': meta['edits'],
                          'pytest_commands_results': meta['pytest_commands_results'],
                          'final_diff': (directory / 'final.diff').read_text(),
                          'runtime_seconds': meta['runtime_seconds'], 'tool_call_count': meta['tool_call_count'],
                          'final_submission_occurred': meta['final_submission_occurred'],
                          'submit_patch_occurred': meta['submit_patch_occurred']}
                line = json.dumps(record) + '\n'
                all_out.write(line)
                if relative == summary['training_candidates'][iid]:
                    best_out.write(line)
    all_path.with_suffix('.tmp').replace(all_path)
    best_path.with_suffix('.tmp').replace(best_path)
    dump(dataset / 'manifest.json', {'verified_trajectories': summary['solution_eligible_trajectories'],
         'selected_tasks': len(summary['training_candidates']), 'selection': summary['training_candidates'],
         'contains_hidden_test_patch': False, 'contains_gold_patch': False,
         'training_started': False, 'complete': summary['complete']})


def process_task(task, timeout, max_attempts=3):
    iid = task['instance_id']
    # Re-evaluate saved patches after an infrastructure correction, without a new solver attempt.
    for path in sorted((OUT / iid).glob('attempt_*/metadata.json')):
        meta = json.loads(path.read_text())
        if meta.get('evaluator_version') != EVALUATOR_VERSION:
            directory = path.parent
            old = directory / 'hidden_eval'
            if old.exists():
                old.rename(directory / f'hidden_eval_before_{time.time_ns()}')
            shutil.copy2(path, directory / f'metadata_before_{time.time_ns()}.json')
            evaluation = evaluate(task, directory)
            sig = signals(directory)
            eligible = meta['real_edit'] and sig['real_pytest'] and evaluation.get('resolved', False)
            meta.update(sig)
            meta.update(evaluator_version=EVALUATOR_VERSION, resolved=evaluation.get('resolved', False),
                        solution_eligible=eligible, end_to_end_eligible=eligible and sig['final_submission_occurred'])
            dump(path, meta)
    existing = list((OUT / iid).glob('attempt_*/metadata.json'))
    if any(json.loads(p.read_text())['resolved'] for p in existing):
        return iid
    for n in range(1, max_attempts + 1):
        directory = OUT / iid / f'attempt_{n}'
        if directory.exists():
            if (directory / 'metadata.json').exists():
                continue
            infra = not (directory / 'trajectory.jsonl').exists()
            if not infra:
                lines = (directory / 'trajectory.jsonl').read_text(errors='replace')
                infra = not signals(directory)['commands'] and ('You’ve hit your usage limit' in lines or 'Usage limit' in lines or 'Too Many Requests' in lines or 'status: 429' in lines)
            if not infra and (directory / 'stderr.log').exists():
                infra = 'failed to spawn code-mode host' in (directory / 'stderr.log').read_text() and not signals(directory)['commands']
            if infra:
                archive = OUT / 'infrastructure_failures'
                archive.mkdir(exist_ok=True)
                directory.rename(archive / f'{iid}_{n}_{time.time_ns()}')
            else:
                result = recover(task, directory, n)
                if result['resolved']:
                    break
                continue
        print(f'{iid} attempt {n}: starting', flush=True)
        result = attempt(task, n, timeout)
        print(f'{iid} attempt {n}: resolved={result["resolved"]} solution_eligible={result["solution_eligible"]}', flush=True)
        if result['resolved']:
            break
    return iid


def main():
    global OUT, WHEELS, PROMPT_PROFILE, EXPERIMENT_ID, COMPETITION_MCP, BASELINE_SYSTEM_PROMPT
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--report-only', action='store_true')
    ap.add_argument('--attempt-timeout', type=int, default=3600)
    ap.add_argument('--workers', type=int, default=6)
    ap.add_argument('--task-ids', nargs='+', help='restrict to exact DEVELOPMENT IDs; excludes validation/Rich4')
    ap.add_argument('--max-attempts', type=int, choices=(1, 2, 3), default=3)
    ap.add_argument('--output-root', type=Path, default=OUT)
    ap.add_argument('--prompt-profile', choices=tuple(PROMPT_PROFILES), default='standard')
    ap.add_argument('--competition-tools', action='store_true',
                    help='expose the exact Gemma competition tool schema over an isolated MCP server')
    ap.add_argument('--selection-gold-informed', action='store_true',
                    help='record that offline gold/evaluator evidence influenced task selection; never passed to solver')
    ap.add_argument('--selection-basis', default=None,
                    help='brief provenance note describing why these task IDs were selected')
    args = ap.parse_args()
    OUT = args.output_root.resolve()
    WHEELS = OUT / 'runtime_wheels'
    PROMPT_PROFILE = args.prompt_profile
    COMPETITION_MCP = args.competition_tools
    if COMPETITION_MCP:
        baseline_zip = ROOT / 'submissions/repro_baseline_v1_candidate_C_20261112.zip'
        expected_prompt_sha = '2be4cd43200c2d250bdaa1493280f467c88cb8730e0510dde6dd181b22340823'
        if not baseline_zip.is_file():
            raise SystemExit('Competition-tool teacher mode requires the frozen repro_baseline_v1 package')
        with zipfile.ZipFile(baseline_zip) as archive:
            BASELINE_SYSTEM_PROMPT = archive.read('prompts/system.md').decode('utf-8')
        if hashlib.sha256(BASELINE_SYSTEM_PROMPT.encode()).hexdigest() != expected_prompt_sha:
            raise SystemExit('Frozen repro_baseline_v1 system prompt hash mismatch')
    EXPERIMENT_ID = 'codex_teacher_' + datetime.now().strftime('%Y%m%dT%H%M%S') + '_' + uuid.uuid4().hex[:8]
    OUT.mkdir(parents=True, exist_ok=True)
    lock = (OUT / 'sweep.lock').open('w')
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    split = json.loads((ROOT / 'local_verify/split.json').read_text())
    eligible_ids = set(split['dev']) - set(split['val']) - HOLDOUT
    ids = sorted(set(args.task_ids) if args.task_ids else eligible_ids)
    invalid = set(ids) - eligible_ids
    if invalid:
        raise SystemExit(f'non-DEVELOPMENT/validation/Rich4 IDs rejected: {sorted(invalid)}')
    assert not set(ids) & (set(split['val']) | HOLDOUT)
    baseline_outcomes = {}
    baseline_checkpoint_sha256 = 'addd2e593112725d2b212f6d9fc8bb341fcaad8b009f5859a18cc55042f4427e'
    if COMPETITION_MCP:
        baseline_path = ROOT / 'gemma4-swe/data/improvement_program_v1/repro_baseline_v1_corrected_scorecard.json'
        baseline = json.loads(baseline_path.read_text())
        baseline_checkpoint_sha256 = baseline['checkpoint_sha256']
        baseline_passes = set(baseline['pass_task_ids'])
        baseline_outcomes = {iid: ('PASS' if iid in baseline_passes else 'FAIL') for iid in ids}
        if any(outcome != 'FAIL' for outcome in baseline_outcomes.values()):
            raise SystemExit('competition-tool acquisition mode accepts only verified repro_baseline_v1 failures')
    if args.report_only:
        summary = report(ids)
        export_dataset(summary)
        print(json.dumps(summary, indent=2))
        return
    if OUT != (ROOT / 'results/codex_teacher').resolve():
        old_wheels = ROOT / 'results/codex_teacher/offline_wheels'
        new_wheels = OUT / 'offline_wheels'
        if old_wheels.exists() and not new_wheels.exists():
            shutil.copytree(old_wheels, new_wheels)
        old_baselines = ROOT / 'results/codex_teacher/frozen_baselines.json'
        new_baselines = OUT / 'frozen_baselines.json'
        if old_baselines.exists() and not new_baselines.exists():
            shutil.copy2(old_baselines, new_baselines)
    ensure_wheels()
    tasks = {}
    # Outer coordinator only. Never print or pass gold patch to the solver.
    for line in (PKG / 'tasks.jsonl').read_text().splitlines():
        if line.strip():
            row = json.loads(line)
            if row['instance_id'] in ids:
                tasks[row['instance_id']] = {k: row[k] for k in ('instance_id', 'repo', 'base_commit', 'problem_statement', 'test_patch')}
    assert set(tasks) == set(ids)
    task_snapshots = {}
    for iid in ids:
        snap = snapshot(tasks[iid])
        task_snapshots[iid] = {
            'snapshot_path': str(snap.resolve()),
            'snapshot_sha256': hashlib.sha256(snap.read_bytes()).hexdigest(),
            'base_commit': tasks[iid]['base_commit'],
            'task_statement_sha256': hashlib.sha256(tasks[iid]['problem_statement'].encode()).hexdigest(),
        }
        valid_snapshot, tree_sha = verify_snapshot_entry(task_snapshots[iid])
        task_snapshots[iid]['snapshot_tree_sha256'] = tree_sha
        task_snapshots[iid]['snapshot_provenance_valid'] = valid_snapshot
        if COMPETITION_MCP and not valid_snapshot:
            raise SystemExit(f'FATAL: exact task snapshot provenance failed for {iid}')
    manifest = {'experiment_id': EXPERIMENT_ID, 'tasks': ids, 'task_snapshots': task_snapshots,
                'excluded_validation': split['val'], 'excluded_holdout': sorted(HOLDOUT),
                'max_attempts': args.max_attempts, 'model': MODEL,
                'prompt_profile': PROMPT_PROFILE,
                'prompt_profile_sha256': hashlib.sha256(PROMPT_PROFILES[PROMPT_PROFILE].encode()).hexdigest(),
                'network': 'solver container networkless; inference-only Unix socket broker',
                'expected_submission': 'normal final response after leaving patch in working tree',
                'selection_gold_informed': bool(args.selection_gold_informed or PROMPT_PROFILE == 'localization_evidence_v1'),
                'selection_basis': (args.selection_basis or
                                    ('existing Codex patch-only PASS evidence; regeneration uses fresh exact task snapshots and no prior attempt context'
                                     if COMPETITION_MCP else 'existing Codex teacher sweep policy')),
                'selection_teacher_evidence_informed': COMPETITION_MCP,
                'selection_teacher_evidence_task_ids': ids if COMPETITION_MCP else [],
                'gold_oracle_passed_to_solver': False,
                'pre_run': True,
                'script_sha256': hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                'tool_protocol': 'Gemma competition schema via MCP' if COMPETITION_MCP else 'Codex native',
                'competition_mcp_server_sha256': hashlib.sha256((ROOT / 'local_verify/codex_competition_mcp.py').read_bytes()).hexdigest() if COMPETITION_MCP else None,
                'baseline_adapter_sha256': baseline_checkpoint_sha256,
                'baseline_outcomes': baseline_outcomes,
                'baseline_scorecard_sha256': hashlib.sha256((ROOT / 'gemma4-swe/data/improvement_program_v1/repro_baseline_v1_corrected_scorecard.json').read_bytes()).hexdigest() if COMPETITION_MCP else None,
                'student_system_prompt_sha256': hashlib.sha256(BASELINE_SYSTEM_PROMPT.encode()).hexdigest() if COMPETITION_MCP else None,
                'evaluator_sha256': hashlib.sha256((ROOT / 'local_verify/codex_teacher_evaluator.py').read_bytes()).hexdigest(),
                'codex_cli_sha256': hashlib.sha256(binary_path().read_bytes()).hexdigest(),
                'environment_image_id': subprocess.check_output(['docker','image','inspect','--format','{{.Id}}',IMAGE],text=True).strip(),
                'attempt_concurrency': max(1, min(args.workers, 12)),
                'attempt_timeout_seconds': args.attempt_timeout}
    if (OUT / 'manifest.json').exists():
        old = json.loads((OUT / 'manifest.json').read_text())
        assert all(old[k] == manifest[k] for k in ('tasks', 'max_attempts', 'model', 'prompt_profile'))
    else:
        dump(OUT / 'manifest.json', manifest)
    errors = {}
    try:
        with ThreadPoolExecutor(max_workers=max(1, min(args.workers, 12))) as pool:
            futures = {pool.submit(process_task, tasks[iid], args.attempt_timeout, args.max_attempts): iid for iid in ids}
            for future in as_completed(futures):
                iid = futures[future]
                try:
                    future.result()
                except Exception as exc:
                    errors[iid] = repr(exc)
                    print(f'{iid}: infrastructure error: {exc}', flush=True)
                    dump(OUT / iid / 'infrastructure_error.json', {'error': repr(exc), 'time': time.time()})
                    if isinstance(exc, ProviderLimitError):
                        LIMIT_PAUSE.set()
                        print('Provider usage limit reached. Pausing new solver sessions; restart resumes safely.', flush=True)
                report(ids)
    finally:
        summary = report(ids)
        export_dataset(summary)
        dump(OUT / 'sweep_status.json', {'complete': summary['complete'], 'paused_for_provider_limit': LIMIT_PAUSE.is_set(),
             'retry_at': PROVIDER_RETRY_AT.isoformat() if PROVIDER_RETRY_AT else None,
             'errors': errors, 'time': time.time()})


if __name__ == '__main__':
    main()
