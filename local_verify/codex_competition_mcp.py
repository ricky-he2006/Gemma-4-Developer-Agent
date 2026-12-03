#!/usr/bin/env python3
"""Minimal stdio MCP server exposing Gemma's competition tool interface.

Runs only inside the networkless per-task teacher container. Every call and
observation is appended to COMPETITION_MCP_LOG. submit_patch captures the diff
in that same task-local Git repository before the evaluator can run.
"""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time
from typing import Any

ROOT = Path(os.environ.get('COMPETITION_MCP_ROOT', '/workspace')).resolve()
LOG = Path(os.environ.get('COMPETITION_MCP_LOG', '/tmp/competition_tool_events.jsonl'))
SUBMIT_DIFF = Path('/tmp/competition_submit.diff')
SUBMIT_META = Path('/tmp/competition_submit.json')
MAX_OUTPUT = 24000
submitted = False
sequence = 0


def _schema(name: str, description: str, properties: dict[str, Any], required: list[str]):
    return {'name': name, 'description': description,
            'inputSchema': {'type': 'object', 'properties': properties,
                            'required': required, 'additionalProperties': False}}


TOOLS = [
    _schema('run_command', 'Run an offline shell command in the task repository.',
            {'command': {'type': 'string'}}, ['command']),
    _schema('read_file', 'Read a file or line range from the task repository.',
            {'filepath': {'type': 'string'}, 'start_line': {'type': 'integer'},
             'end_line': {'type': 'integer'}}, ['filepath']),
    _schema('edit_file', 'Replace one exact unique old_string with new_string in an existing file.',
            {'filepath': {'type': 'string'}, 'old_string': {'type': 'string'},
             'new_string': {'type': 'string'}, 'allow_multiple': {'type': 'boolean'}},
            ['filepath', 'old_string', 'new_string']),
    _schema('write_file', 'Create a new file in the task repository.',
            {'filepath': {'type': 'string'}, 'content': {'type': 'string'}}, ['filepath', 'content']),
    _schema('get_status', 'Return concise task, tool-call, and patch-submission status.', {}, []),
    _schema('submit_patch', 'Capture and submit the current task-local Git patch. Call once, as the final tool action.', {}, []),
]
BY_NAME = {tool['name']: tool for tool in TOOLS}


def _path(value: Any) -> Path:
    if not isinstance(value, str) or not value.strip():
        raise ValueError('path must be a non-empty string')
    raw = Path(value)
    if raw.is_absolute():
        candidate = raw.resolve()
    else:
        candidate = (ROOT / raw).resolve()
    if candidate != ROOT and ROOT not in candidate.parents:
        raise ValueError('path escapes the task repository')
    return candidate


def _git_patch() -> bytes:
    top = subprocess.check_output(['git', '-C', str(ROOT), 'rev-parse', '--show-toplevel'], text=True).strip()
    if Path(top).resolve() != ROOT:
        raise RuntimeError(f'task-local Git root mismatch: {top}')
    subprocess.run(['git', '-C', str(ROOT), 'add', '-N', '.'], check=True,
                   stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)
    return subprocess.check_output(['git', '-C', str(ROOT), 'diff', '--binary', 'HEAD'])


def _run(name: str, args: dict[str, Any]) -> tuple[dict[str, Any], bool]:
    global submitted
    if submitted:
        return {'status': 'error', 'error': 'submit_patch already called; no further tools are allowed'}, True
    if name not in BY_NAME:
        return {'status': 'error', 'error': 'unknown tool'}, True
    props = BY_NAME[name]['inputSchema']['properties']
    if set(args) - set(props):
        return {'status': 'error', 'error': f'unexpected arguments: {sorted(set(args)-set(props))}'}, True
    missing = set(BY_NAME[name]['inputSchema'].get('required', [])) - set(args)
    if missing:
        return {'status': 'error', 'error': f'missing required arguments: {sorted(missing)}'}, True
    if name == 'run_command':
        command = args['command']
        if not isinstance(command, str) or not command.strip():
            return {'status': 'error', 'error': 'command must be a non-empty string'}, True
        try:
            proc = subprocess.run(['bash', '-lc', command], cwd=ROOT, text=True,
                                  stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                  timeout=300, check=False)
            output = proc.stdout or ''
            if len(output) > MAX_OUTPUT:
                output = output[:12000] + '\n...[truncated]...\n' + output[-8000:]
            return {'exit_code': proc.returncode, 'output': output, 'command': command}, False
        except subprocess.TimeoutExpired as exc:
            return {'status': 'error', 'error': 'command timed out after 300 seconds',
                    'output': (exc.stdout or b'').decode(errors='replace')[-8000:] if isinstance(exc.stdout, bytes) else (exc.stdout or '')[-8000:]}, True
    if name == 'read_file':
        path = _path(args['filepath'])
        if not path.is_file():
            return {'status': 'error', 'error': f'file not found: {args["filepath"]}'}, True
        lines = path.read_text(encoding='utf-8', errors='replace').splitlines()
        start = max(1, int(args.get('start_line') or 1))
        end = min(len(lines), int(args.get('end_line') or start + 149), start + 149)
        content = '\n'.join(f'{i}:{lines[i-1]}' for i in range(start, end + 1))
        if len(content) > 10000:
            content = content[:10000]
        return {'status': 'ok', 'filepath': str(path.relative_to(ROOT)), 'start_line': start,
                'end_line': max(start - 1, end), 'total_lines': len(lines),
                'is_truncated': end < len(lines) or len(content) >= 10000,
                'content': content}, False
    if name == 'edit_file':
        path = _path(args['filepath']); old = args['old_string']; new = args['new_string']
        if not isinstance(old, str) or not old:
            return {'status': 'error', 'error': 'old_string must be a non-empty string'}, True
        if not isinstance(new, str):
            return {'status': 'error', 'error': 'new_string must be a string'}, True
        if not path.is_file():
            return {'status': 'error', 'error': 'edit_file target must already exist'}, True
        text = path.read_text(encoding='utf-8')
        count = text.count(old)
        if count != 1 and not (args.get('allow_multiple') is True and count > 1):
            return {'status': 'error', 'error': f'old_string must match exactly once; matched {count}'}, True
        path.write_text(text.replace(old, new) if args.get('allow_multiple') is True else text.replace(old, new, 1), encoding='utf-8')
        return {'status': 'ok', 'filepath': str(path.relative_to(ROOT))}, False
    if name == 'write_file':
        path = _path(args['filepath']); content = args['content']
        if not isinstance(content, str):
            return {'status': 'error', 'error': 'content must be a string'}, True
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(content, encoding='utf-8')
        return {'status': 'ok', 'filepath': str(path.relative_to(ROOT)), 'size': path.stat().st_size}, False
    if name == 'get_status':
        status = subprocess.check_output(['git', '-C', str(ROOT), 'status', '--short'], text=True)
        return {'status': 'ok', 'task_git_root': str(ROOT), 'tool_calls': sequence,
                'patch_submitted': submitted, 'working_tree': status[-10000:]}, False
    if name == 'submit_patch':
        patch = _git_patch()
        SUBMIT_DIFF.write_bytes(patch)
        digest = hashlib.sha256(patch).hexdigest()
        meta = {'status': 'ok', 'submitted': bool(patch), 'patch_size': len(patch), 'patch_sha256': digest,
                'files_changed': len(subprocess.check_output(['git', '-C', str(ROOT), 'diff', '--name-only', 'HEAD'], text=True).splitlines()),
                'task_git_root': str(ROOT),
                'timestamp_unix': time.time()}
        SUBMIT_META.write_text(json.dumps(meta, indent=2) + '\n')
        submitted = True
        return meta, False
    return {'status': 'error', 'error': 'unhandled tool'}, True


def _record(record: dict[str, Any]) -> None:
    LOG.parent.mkdir(parents=True, exist_ok=True)
    with LOG.open('a', encoding='utf-8') as fh:
        fh.write(json.dumps(record, ensure_ascii=False) + '\n')


def _send(msg: dict[str, Any]) -> None:
    sys.stdout.write(json.dumps(msg, ensure_ascii=False) + '\n')
    sys.stdout.flush()


def main() -> None:
    global sequence
    for raw in sys.stdin:
        try:
            req = json.loads(raw)
            method = req.get('method')
            ident = req.get('id')
            if method == 'notifications/initialized' or method == 'notifications/cancelled':
                continue
            if method == 'initialize':
                _send({'jsonrpc': '2.0', 'id': ident, 'result': {
                    'protocolVersion': '2024-11-05',
                    'capabilities': {'tools': {'listChanged': False}},
                    'serverInfo': {'name': 'gemma-competition-tools', 'version': '1.0.0'}}})
            elif method == 'ping':
                _send({'jsonrpc': '2.0', 'id': ident, 'result': {}})
            elif method == 'tools/list':
                _send({'jsonrpc': '2.0', 'id': ident, 'result': {'tools': TOOLS}})
            elif method == 'tools/call':
                params = req.get('params') or {}; name = params.get('name'); args = params.get('arguments') or {}
                started = time.time()
                if not isinstance(args, dict): result, is_error = {'status': 'error', 'error': 'arguments must be an object'}, True
                else:
                    try: result, is_error = _run(str(name), args)
                    except Exception as exc: result, is_error = {'status': 'error', 'error': f'{type(exc).__name__}: {exc}'}, True
                sequence += 1
                event = {'sequence': sequence, 'request_id': ident, 'name': name,
                         'arguments': args, 'result': result, 'is_error': is_error,
                         'started_at_unix': started, 'finished_at_unix': time.time()}
                _record(event)
                _send({'jsonrpc': '2.0', 'id': ident, 'result': {
                    'content': [{'type': 'text', 'text': json.dumps(result, ensure_ascii=False)}],
                    'isError': is_error}})
            else:
                if ident is not None:
                    _send({'jsonrpc': '2.0', 'id': ident,
                           'error': {'code': -32601, 'message': f'method not found: {method}'}})
        except Exception as exc:
            try:
                req = json.loads(raw); ident = req.get('id')
            except Exception: ident = None
            if ident is not None:
                _send({'jsonrpc': '2.0', 'id': ident,
                       'error': {'code': -32603, 'message': f'{type(exc).__name__}: {exc}'}})


if __name__ == '__main__':
    main()
