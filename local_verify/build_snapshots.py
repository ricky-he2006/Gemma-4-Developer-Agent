#!/usr/bin/env python3
"""Build verifier snapshots from public GitHub checkouts at each task's base_commit.

The competition tarballs are not on disk and there is no Kaggle API token.
Each archive is a one-commit git repo whose tree matches base_commit, which
is what local_verify/in_container.py needs in order to apply a patch.
"""
import json
import subprocess
import tarfile
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
REPOS = {
    "fastapi/fastapi": ROOT / ".cache/repos/fastapi",
    "Textualize/rich": ROOT / ".cache/repos/rich",
    "psf/requests": ROOT / ".cache/repos/requests",
    "encode/httpx": ROOT / ".cache/repos/httpx",
}
OUT = ROOT / "gemma-4-developer-agent" / "snapshots"
TASKS = ROOT / "gemma-4-developer-agent" / "tasks.jsonl"


def run(cmd, cwd):
    p = subprocess.run(cmd, cwd=cwd, capture_output=True, text=True)
    if p.returncode != 0:
        raise RuntimeError((p.stderr or p.stdout)[-800:])


def ensure_commit(repo_dir: Path, sha: str) -> None:
    p = subprocess.run(
        ["git", "cat-file", "-e", f"{sha}^{{commit}}"],
        cwd=repo_dir, capture_output=True, text=True,
    )
    if p.returncode == 0:
        return
    run(["git", "fetch", "--filter=blob:none", "origin", sha], repo_dir)


def pack(repo_dir: Path, sha: str, dest: Path) -> None:
    ensure_commit(repo_dir, sha)
    with tempfile.TemporaryDirectory(prefix="snap_") as td:
        td = Path(td)
        tree = td / "tree.tar"
        with open(tree, "wb") as f:
            subprocess.run(
                ["git", "archive", "--format=tar", sha],
                cwd=repo_dir, stdout=f, check=True,
            )
        repo = td / "repo"
        repo.mkdir()
        subprocess.run(["tar", "-xf", str(tree), "-C", str(repo)], check=True)
        run(["git", "init", "-q"], repo)
        run(["git", "config", "user.email", "agent@eval"], repo)
        run(["git", "config", "user.name", "Agent"], repo)
        run(["git", "add", "-A"], repo)
        run(["git", "commit", "-q", "-m", f"snapshot {sha}"], repo)
        tmp = dest.with_suffix(".tgz.partial")
        with tarfile.open(tmp, "w:gz") as tf:
            tf.add(repo, arcname="repo")
        tmp.replace(dest)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    tasks = [json.loads(line) for line in TASKS.read_text().splitlines() if line.strip()]
    ok = skip = fail = 0
    for i, task in enumerate(tasks, 1):
        repo = task["repo"]
        num = task["instance_id"].rsplit("_", 1)[-1]
        name = f"{repo.split('/')[1]}_{num}.tgz"
        dest = OUT / name
        if dest.exists() and dest.stat().st_size > 0:
            skip += 1
            continue
        print(f"[{i}/{len(tasks)}] {name}", flush=True)
        try:
            pack(REPOS[repo], task["base_commit"], dest)
            ok += 1
        except Exception as e:  # noqa: BLE001
            fail += 1
            print(f"  FAIL {name}: {e}", flush=True)
    print(f"DONE built={ok} skipped={skip} failed={fail} dir={OUT}", flush=True)


if __name__ == "__main__":
    main()
