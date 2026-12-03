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

ROOT = Path(__file__).resolve().parents[1]
PKG = ROOT / 'gemma-4-developer-agent'
OUT = ROOT / 'results/codex_teacher'
IMAGE = 'gemma4-sandbox:local'
HOLDOUT = {'rich_2943', 'rich_3468', 'rich_4077', 'rich_3278'}
MODEL = 'gpt-6.1-sol'
EVALUATOR_VERSION = 'offline-protected-restore-pytest8-v4'
PROMPT_PROFILE = 'standard'
EXPERIMENT_ID = None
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
    for source in [PKG / 'wheels', OUT / 'offline_wheels', ROOT / 'local_verify' / 'offline_wheels']:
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
    """Create a standalone snapshot at the exact declared task commit.

    ``git archive`` honors export attributes that may omit tracked files, so
    rebuilding a synthetic commit from that archive can silently produce a
    different tree. Fetch and check out the exact commit in an isolated repo.
    """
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
        with tempfile.TemporaryDirectory(prefix='codex_base_') as td:
            clean = Path(td) / 'repo'
            run(['git', 'init', '-q', str(clean)])
            run(['git', '-C', str(clean), 'fetch', '--no-tags', '--depth=1', str(mirror), base])
            run(['git', '-C', str(clean), 'checkout', '--detach', 'FETCH_HEAD'])
            clean_head = git('rev-parse', 'HEAD', cwd=clean)
            tree = git('rev-parse', 'HEAD^{tree}', cwd=clean)
            assert clean_head == base, (clean_head, base)
            assert git('status', '--porcelain', cwd=clean) == ''
            dump(dest.with_suffix('.provenance.json'), {
                'base_commit': base, 'tree': tree, 'clean_head': clean_head,
                'source': str(mirror),
                'method': 'isolated shallow fetch of exact declared commit; detached checkout',
                'git_archive_used': False,
            })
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
    snapshot_sha256 = hashlib.sha256(snap.read_bytes()).hexdigest()
    docker('cp', snap, f'{name}:/tmp/base.tgz')
    docker('cp', PKG / 'sandbox/setup.py', f'{name}:/sandbox/original_setup.py')
    docker('cp', ROOT / 'local_verify/codex_teacher_setup.py', f'{name}:/sandbox/setup.py')
    docker('cp', str(WHEELS) + '/.', f'{name}:/wheels')
    rg = binary_path().parent.parent / 'codex-path/rg'
    docker('cp', rg, f'{name}:/usr/local/bin/rg')
    script = """
import os,pathlib,tarfile,subprocess,shutil,json
with tarfile.open('/tmp/base.tgz') as t: t.extractall('/tmp/base',filter='data')
repos=list(pathlib.Path('/tmp/base').rglob('.git'))
assert len(repos)==1
for p in repos[0].parent.iterdir(): shutil.move(str(p),'/workspace/'+p.name)
def git(*args): return subprocess.check_output(['git','-C','/workspace',*args],text=True).strip()
expected=__BASE__
head=git('rev-parse','HEAD')
message=git('log','-1','--format=%s')
assert head==expected or message=='snapshot '+expected,(head,message,expected)
status=subprocess.check_output(['git','-C','/workspace','status','--porcelain']).decode('utf-8').rstrip('\\n')
normalized=[]
for line in status.splitlines():
    code,path=line[:2],line[3:]
    assert code in (' M','M '),('unexpected snapshot dirtiness',line)
    target=pathlib.Path('/workspace')/path
    assert target.is_symlink(),('non-symlink snapshot modification',path)
    indexed=subprocess.check_output(['git','-C','/workspace','show','HEAD:'+path]).decode('utf-8')
    actual=os.readlink('/workspace/'+path)
    assert indexed == actual+'/',('unrecognized tar extraction normalization',path,repr(indexed),repr(actual))
    normalized.append({'path':path,'git_target':indexed,'materialized_target':actual,'normalization':'tarfile strips one trailing slash from symlink'})
if normalized:
    subprocess.run(['git','-C','/workspace','add','-A'],check=True)
    subprocess.run(['git','-C','/workspace','commit','-qm','record deterministic snapshot extraction normalization'],check=True)
state={'expected_base_commit':expected,'snapshot_head':head,'snapshot_message':message,
       'snapshot_archive_sha256':__SNAPSHOT_SHA256__,'post_extract_git_status':status,
       'normalized_symlinks':normalized,'materialized_tree':git('rev-parse','HEAD^{tree}'),
       'materialized_head':git('rev-parse','HEAD')}
pathlib.Path('/tmp/snapshot_state.json').write_text(json.dumps(state,indent=2)+'\\n')
print(json.dumps(state))
subprocess.run(['python3','/sandbox/setup.py',__REPO__],cwd='/workspace',check=True)
subprocess.run(['git','-C','/workspace','add','-A'],check=True)
subprocess.run(['git','-C','/workspace','commit','-qm','teacher environment baseline','--allow-empty'],check=True)
shutil.rmtree('/tmp/base'); pathlib.Path('/tmp/base.tgz').unlink(); shutil.rmtree('/sandbox')
""".replace('__BASE__', repr(task['base_commit'])).replace('__REPO__', repr(task['repo'])).replace('__SNAPSHOT_SHA256__', repr(snapshot_sha256))
    with (directory / 'setup.log').open('w') as log:
        docker('exec', name, 'python3', '-c', script, stdout=log, stderr=subprocess.STDOUT, timeout=2400)
    docker('cp', f'{name}:/tmp/snapshot_state.json', directory / 'snapshot_state.json')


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


def attempt(task, number, timeout):
    directory = OUT / task['instance_id'] / f'attempt_{number}'
    directory.mkdir(parents=True, exist_ok=False)
    name = 'codex_teacher_' + uuid.uuid4().hex[:16]
    dump(directory / 'status.json', {'state': 'started', 'started_at': time.time(), 'container': name})
    started = time.monotonic()
    # Keep sockets under the workspace: snap-packaged Docker has a private /tmp.
    # AF_UNIX socket paths are limited to roughly 108 bytes. Keep this short
    # workspace-local directory independent of the experiment output path.
    with tempfile.TemporaryDirectory(prefix='.broker_', dir=ROOT) as temp:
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
            cfg = sockdir / 'config.toml'
            cfg.write_text(config)
            docker('exec', name, 'mkdir', '-p', '/opt/codex_home')
            docker('cp', cfg, f'{name}:/opt/codex_home/config.toml')
            # Fail early if the inference-only channel is not reachable.
            probe = "import urllib.request; r=urllib.request.Request('http://127.0.0.1:8765/health');\ntry: urllib.request.urlopen(r)\nexcept urllib.error.HTTPError as e: assert e.code==501"
            docker('exec', name, 'python3', '-c', probe)
            prompt = ('Fix the issue in the target repository using repository inspection, search, edits, shell, and tests. '
                      + PROMPT_PROFILES[PROMPT_PROFILE] +
                      'Finish by leaving the final patch in the working tree and '
                      'giving a final response summarizing the fix and tests; this is the expected final submission. '
                      'Do not use internet or web tools.\n\nTarget repository: ' + task['repo'] +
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
            snapshot_state_path = directory / 'snapshot_state.json'
            snapshot_state = json.loads(snapshot_state_path.read_text())
            snapshot_archive = OUT / 'snapshots' / (task['instance_id'] + '.tgz')
            metadata = {'experiment_id': EXPERIMENT_ID,
                        'attempt_id': f'{EXPERIMENT_ID}:{task["instance_id"]}:{number}',
                        'task_id': task['instance_id'], 'attempt': number, 'repo': task['repo'],
                        'evaluator_version': EVALUATOR_VERSION,
                        'runner_sha256': hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                        'base_commit': task['base_commit'], 'model': MODEL, 'solver_exit_code': exit_code,
                        'snapshot_archive_path': str(snapshot_archive.relative_to(ROOT)),
                        'snapshot_archive_sha256': hashlib.sha256(snapshot_archive.read_bytes()).hexdigest(),
                        'materialized_snapshot_state': snapshot_state,
                        'materialized_snapshot_state_sha256': hashlib.sha256(snapshot_state_path.read_bytes()).hexdigest(),
                        'runtime_seconds': runtime, 'total_runtime_seconds': time.monotonic() - started,
                        'no_forbidden_information': True, 'no_web': True, 'real_edit': changed,
                        'solution_eligible': eligible,
                        'end_to_end_eligible': eligible and sig['final_submission_occurred'],
                        'resolved': evaluation.get('resolved', False), **sig}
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
    result['patch_evidence_candidates'] = {}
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
            result['patch_evidence_candidates'][iid] = f"{iid}/attempt_{best['attempt']}"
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
              'These Codex CLI traces are solution evidence only and are not Gemma-schema SFT rows.', '',
              'The expected CLI submission is a completed final response with the patch left in the working tree. Actual submit_patch calls are recorded separately.', '',
              result['comparison_notes'], '', '## Full report', '', '```json', json.dumps(result, indent=2), '```', '']
    (OUT / 'report.md').write_text('\n'.join(lines))
    return result


def export_dataset(summary):
    """Export immutable patch evidence; Codex traces are never Gemma SFT rows."""
    dataset = OUT / 'patch_evidence'
    dataset.mkdir(exist_ok=True)
    all_path = dataset / 'verified_patch_evidence.jsonl'
    best_path = dataset / 'selected_patch_evidence.jsonl'
    with all_path.with_suffix('.tmp').open('w') as all_out, best_path.with_suffix('.tmp').open('w') as best_out:
        for iid in sorted(summary['patch_evidence_candidates']):
            for path in sorted((OUT / iid).glob('attempt_*/metadata.json')):
                meta = json.loads(path.read_text())
                if not meta['solution_eligible']:
                    continue
                directory = path.parent
                relative = str(directory.relative_to(OUT))
                record = {'task_id': iid, 'attempt': meta['attempt'], 'source': relative,
                          'solution_eligible': True, 'end_to_end_eligible': meta['end_to_end_eligible'],
                          'patch_evidence_only': True, 'gemma_schema_compatible': False,
                          'training_eligible': False,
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
                if relative == summary['patch_evidence_candidates'][iid]:
                    best_out.write(line)
    all_path.with_suffix('.tmp').replace(all_path)
    best_path.with_suffix('.tmp').replace(best_path)
    dump(dataset / 'manifest.json', {'verified_patch_evidence': summary['solution_eligible_trajectories'],
         'selected_tasks': len(summary['patch_evidence_candidates']), 'selection': summary['patch_evidence_candidates'],
         'gemma_schema_compatible': False, 'training_eligible': False,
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
    global OUT, WHEELS, PROMPT_PROFILE, EXPERIMENT_ID
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--report-only', action='store_true')
    ap.add_argument('--attempt-timeout', type=int, default=3600)
    ap.add_argument('--workers', type=int, default=6)
    ap.add_argument('--task-ids', nargs='+', help='restrict to exact DEVELOPMENT IDs; excludes validation/Rich4')
    ap.add_argument('--max-attempts', type=int, choices=(1, 2, 3), default=3)
    ap.add_argument('--output-root', type=Path, default=OUT)
    ap.add_argument('--prompt-profile', choices=tuple(PROMPT_PROFILES), default='standard')
    args = ap.parse_args()
    OUT = args.output_root.resolve()
    WHEELS = OUT / 'runtime_wheels'
    PROMPT_PROFILE = args.prompt_profile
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
    manifest = {'experiment_id': EXPERIMENT_ID, 'tasks': ids, 'task_snapshots': task_snapshots,
                'excluded_validation': split['val'], 'excluded_holdout': sorted(HOLDOUT),
                'max_attempts': args.max_attempts, 'model': MODEL,
                'prompt_profile': PROMPT_PROFILE,
                'prompt_profile_sha256': hashlib.sha256(PROMPT_PROFILES[PROMPT_PROFILE].encode()).hexdigest(),
                'network': 'solver container networkless; inference-only Unix socket broker',
                'expected_submission': 'normal final response after leaving patch in working tree',
                'selection_gold_informed': PROMPT_PROFILE == 'localization_evidence_v1',
                'gold_oracle_passed_to_solver': False,
                'pre_run': True,
                'script_sha256': hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                'evaluator_sha256': hashlib.sha256((ROOT / 'local_verify/codex_teacher_evaluator.py').read_bytes()).hexdigest(),
                'codex_cli_sha256': hashlib.sha256(binary_path().read_bytes()).hexdigest(),
                'environment_image_id': subprocess.check_output(['docker','image','inspect','--format','{{.Id}}',IMAGE],text=True).strip(),
                'runtime_wheels': [
                    {'filename': p.name, 'sha256': hashlib.sha256(p.read_bytes()).hexdigest()}
                    for p in sorted(WHEELS.glob('*.whl'))
                ],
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
