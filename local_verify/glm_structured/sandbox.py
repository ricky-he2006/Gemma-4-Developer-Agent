"""Docker sandbox helpers for the structured GLM teacher.

Reuses gemma4-sandbox:local, existing snapshots, wheels, and setup.py.
Network is disabled. Gold/test_patch are never mounted into the solver.
"""

from __future__ import annotations

import base64
import json
import subprocess
import time
import uuid
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
PKG = ROOT / "gemma-4-developer-agent"
IMAGE = "gemma4-sandbox:local"


def docker(args: list[str], timeout: int | None = 600, check: bool = False,
           capture: bool = True, input_text: str | None = None) -> subprocess.CompletedProcess:
    kw: dict[str, Any] = {
        "args": ["docker", *args],
        "text": True,
        "timeout": timeout,
        "input": input_text,
    }
    if capture:
        kw["capture_output"] = True
    proc = subprocess.run(**kw)
    if check and proc.returncode != 0:
        raise RuntimeError(
            f"docker {' '.join(args[:6])} failed rc={proc.returncode}: "
            f"{(proc.stderr or proc.stdout or '')[-2000:]}"
        )
    return proc


def snapshot_for_task(task: dict) -> Path:
    """Resolve snapshot path used by local verify / harness."""
    # Preferred short name used in gemma-4-developer-agent/snapshots/
    short = PKG / "snapshots" / f"{task['instance_id']}.tgz"
    if short.is_file():
        return short
    alt = PKG / "snapshots" / (
        f"{task['repo'].split('/')[-1]}_{task['instance_id'].rsplit('_', 1)[-1]}.tgz"
    )
    if alt.is_file():
        return alt
    raise FileNotFoundError(f"No snapshot for {task['instance_id']}")


class Sandbox:
    def __init__(self, task: dict, attempt_dir: Path) -> None:
        self.task = task
        self.attempt_dir = Path(attempt_dir)
        self.attempt_dir.mkdir(parents=True, exist_ok=True)
        self.name = f"glm_v2_{task['instance_id']}_{uuid.uuid4().hex[:10]}"
        self.started = False

    def start(self) -> None:
        docker(["run", "-d", "--name", self.name, "--network", "none",
                "--cap-drop", "ALL", IMAGE, "sleep", "infinity"],
               check=True, timeout=120)
        self.started = True
        self._prepare()

    def _prepare(self) -> None:
        snap = snapshot_for_task(self.task)
        docker(["cp", str(snap), f"{self.name}:/tmp/base.tgz"], check=True, timeout=300)
        docker(["cp", str(PKG / "sandbox" / "setup.py"),
                f"{self.name}:/sandbox/setup.py"], check=True, timeout=60)
        # Copy wheels directory contents.
        wheels = PKG / "wheels"
        if wheels.is_dir():
            docker(["exec", self.name, "mkdir", "-p", "/wheels"], check=True, timeout=30)
            docker(["cp", f"{wheels}/.", f"{self.name}:/wheels"], check=True, timeout=600)

        script = r"""
import json, pathlib, shutil, subprocess, tarfile, sys
ws = pathlib.Path('/workspace')
for p in list(ws.iterdir()):
    if p.name not in ('.', '..'):
        if p.is_dir():
            shutil.rmtree(p, ignore_errors=True)
        else:
            p.unlink(missing_ok=True)
with tarfile.open('/tmp/base.tgz') as t:
    t.extractall('/tmp/base', filter='data')
base = pathlib.Path('/tmp/base')
gits = list(base.rglob('.git'))
root = gits[0].parent if gits else (next(base.iterdir()) if any(base.iterdir()) else base)
for p in root.iterdir():
    shutil.move(str(p), str(ws / p.name))
def git(*a):
    return subprocess.check_output(['git','-C','/workspace',*a], text=True).strip()
# Ensure a baseline commit exists for later diffs.
try:
    git('rev-parse', 'HEAD')
except Exception:
    subprocess.check_call(['git','-C','/workspace','init','-q'])
    subprocess.check_call(['git','-C','/workspace','config','user.name','glm-teacher'])
    subprocess.check_call(['git','-C','/workspace','config','user.email','glm@local'])
    subprocess.check_call(['git','-C','/workspace','add','-A'])
    subprocess.check_call(['git','-C','/workspace','commit','-qm','snapshot baseline','--allow-empty'])
# Install editable package + test deps from wheels (offline).
rc = subprocess.call(['python3','/sandbox/setup.py', sys.argv[1]], cwd='/workspace')
subprocess.check_call(['git','-C','/workspace','add','-A'])
subprocess.check_call(['git','-C','/workspace','commit','-qm','teacher environment baseline','--allow-empty'])
print(json.dumps({'setup_rc': rc, 'head': git('rev-parse','HEAD')}))
"""
        log_path = self.attempt_dir / "setup.log"
        with log_path.open("w", encoding="utf-8") as log:
            proc = docker(
                ["exec", self.name, "python3", "-c", script, self.task["repo"]],
                timeout=2400, capture=True,
            )
            log.write(proc.stdout or "")
            log.write(proc.stderr or "")
        if proc.returncode != 0:
            raise RuntimeError(f"sandbox setup failed: {(proc.stderr or proc.stdout or '')[-2000:]}")

    def exec(self, command: str, timeout: int = 180) -> dict[str, Any]:
        """Run a shell command in /workspace."""
        # Use bash -lc so PATH and cwd behave predictably.
        full = f"cd /workspace && {command}"
        t0 = time.time()
        proc = docker(
            ["exec", self.name, "bash", "-lc", full],
            timeout=timeout, capture=True,
        )
        out = (proc.stdout or "") + (("\n" + proc.stderr) if proc.stderr else "")
        # Cap observation size for the model.
        if len(out) > 24000:
            out = out[:12000] + "\n...[truncated]...\n" + out[-8000:]
        return {
            "exit_code": proc.returncode,
            "output": out,
            "duration_s": round(time.time() - t0, 2),
            "command": command,
        }

    def read_file(self, path: str, start_line: int | None = None, end_line: int | None = None) -> dict[str, Any]:
        rel = path.lstrip("/")
        if rel.startswith("workspace/"):
            rel = rel[len("workspace/"):]
        # Prefer python for stable line slicing.
        s = start_line or 1
        e = end_line or (s + 250)
        cmd = (
            "python3 - <<'PY'\n"
            "from pathlib import Path\n"
            f"p = Path({rel!r})\n"
            "if not p.is_file():\n"
            "    p = Path('/workspace') / p\n"
            "if not p.is_file():\n"
            "    print('ERROR: file not found: ' + str(p)); raise SystemExit(2)\n"
            "lines = p.read_text(encoding='utf-8', errors='replace').splitlines()\n"
            f"s, e = {s}, {e}\n"
            "s = max(1, s); e = min(len(lines), e)\n"
            "print(f'FILE {p} lines {s}-{e} of {len(lines)}')\n"
            "for i in range(s, e+1):\n"
            "    print(f'{i}:' + lines[i-1])\n"
            "PY"
        )
        return self.exec(cmd, timeout=60)

    def write_file(self, path: str, content: str) -> dict[str, Any]:
        rel = path
        if rel.startswith("/workspace/"):
            rel = rel[len("/workspace/"):]
        b64 = base64.b64encode(content.encode("utf-8")).decode("ascii")
        cmd = (
            "python3 - <<'PY'\n"
            "from pathlib import Path\n"
            "import base64\n"
            f"p = Path('/workspace') / {rel!r}\n"
            "p.parent.mkdir(parents=True, exist_ok=True)\n"
            f"p.write_bytes(base64.b64decode({b64!r}))\n"
            "print('wrote', p, 'bytes', p.stat().st_size)\n"
            "PY"
        )
        return self.exec(cmd, timeout=60)

    def edit_file(self, path: str, old: str, new: str) -> dict[str, Any]:
        rel = path
        if rel.startswith("/workspace/"):
            rel = rel[len("/workspace/"):]
        blob = base64.b64encode(json.dumps({"path": rel, "old": old, "new": new}).encode()).decode("ascii")
        cmd = (
            "python3 - <<'PY'\n"
            "import json, base64\n"
            "from pathlib import Path\n"
            f"spec = json.loads(base64.b64decode({blob!r}))\n"
            "p = Path('/workspace') / spec['path']\n"
            "text = p.read_text(encoding='utf-8')\n"
            "old, new = spec['old'], spec['new']\n"
            "n = text.count(old)\n"
            "if n == 0:\n"
            "    print(json.dumps({'status':'error','reason':'old_string not found'}))\n"
            "elif n > 1:\n"
            "    print(json.dumps({'status':'error','reason':f'old_string matched {n} times; make it unique'}))\n"
            "else:\n"
            "    p.write_text(text.replace(old, new, 1), encoding='utf-8')\n"
            "    print(json.dumps({'status':'ok','path':str(p)}))\n"
            "PY"
        )
        return self.exec(cmd, timeout=60)

    def diff(self) -> str:
        res = self.exec(
            "git add -N . >/dev/null 2>&1; git diff --binary HEAD",
            timeout=120,
        )
        return res.get("output") or ""

    def stop(self) -> None:
        if not self.started:
            return
        docker(["rm", "-f", self.name], timeout=120, capture=True)
        self.started = False

    def __enter__(self) -> "Sandbox":
        self.start()
        return self

    def __exit__(self, *exc: object) -> None:
        self.stop()
