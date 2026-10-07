#!/usr/bin/env python3
"""Build oracle SWE trajectories from the published tasks (spec §4-§6).

For each task in the requested split (default: train ONLY — validation gold
never enters training data):

  1. unpack the real snapshot tgz into a temp dir,
  2. parse the gold patch into per-file hunks,
  3. emit the efficient oracle path in the harness interaction format:
       user prompt (issue + budget + workspace layout)
       -> run_command  : the fast_triage heredoc command (REAL output,
                         produced by actually running triage.py on the
                         unpacked snapshot with gold-derived keywords)
       -> read_file    : tight ranges around the changed code (REAL content,
                         with the harness 150-line / 10,000-char cap applied)
       -> edit_file /  : gold old/new strings (simulated success responses,
         write_file      flagged in metrics.simulated_outputs)
       -> run_command  : targeted pytest (simulated pass, flagged)
       -> submit_patch : REAL patch size + file count
       -> final 1-2 sentence summary

Output:  data/trajectories/<task_id>.json  +  data/trajectories/stats.json
         {task_id, repo, split, source, metrics{...}, messages[{role,...}]}

Usage:
  python scripts/build_trajectories.py                 # train split, all
  python scripts/build_trajectories.py --limit 5       # quick smoke
  python scripts/build_trajectories.py --ids fastapi_15588

Tool-response shapes below are canonical approximations of the swegemma
harness; the first L2 run on the Spark must diff one real trace against a
synthetic trajectory and correct any shape mismatch (see README).
"""
import argparse
import hashlib
import json
import os
import re
import shutil
import sys
import tarfile
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
PIPE = os.path.dirname(HERE)                       # gemma4-swe/
PROJ = os.path.dirname(PIPE)                       # project root
TASKS = os.path.join(PROJ, "gemma-4-developer-agent", "tasks.jsonl")
SNAPS = os.path.join(PROJ, "gemma-4-developer-agent", "snapshots")
SPLIT = os.path.join(PROJ, "local_verify", "split.json")
TRIAGE = os.path.join(PROJ, "submissions", "submission_2",
                      "skills", "fast_triage", "scripts", "triage.py")
OUT = os.path.join(PIPE, "data", "trajectories")

# harness caps (from the harness README / system prompt)
READ_MAX_LINES = 150
READ_MAX_CHARS = 10_000
# submission_2 budget — the policy the trajectories are training toward
BUDGET = ("Time budget: 4.5 minutes (270 s)  |  Tool call budget: 60  |  "
          "Turn budget: 100  |  Per-command timeout: 120 s")

ENV_RULES = (
    "Offline environment: no network, no pip install. Work only under "
    "/workspace. Do not modify or delete test files, conftest.py, or "
    "pytest.ini — changes there are discarded before grading. Scratch "
    "scripts belong in /tmp. submit_patch() and get_status() are free "
    "and do not count against the tool call budget."
)

SYMBOL_RE = re.compile(r"^\s{0,12}(?:async\s+)?(def|class)\s+([A-Za-z_]\w*)")
HUNK_RE = re.compile(r"^@@ -(\d+)(?:,(\d+))? \+(\d+)(?:,(\d+))? @@")
TOKEN_RE = re.compile(r"\b[A-Za-z_][A-Za-z0-9_]{3,}\b")
STOP = {
    "True", "False", "None", "return", "import", "from", "def", "class",
    "self", "raise", "with", "yield", "lambda", "async", "await", "print",
    "str", "int", "float", "list", "dict", "tuple", "set", "type", "None",
    "value", "values", "items", "error", "errors", "result", "results",
    "test", "tests", "assert", "NoneType", "raise", "ValueError",
}


# --------------------------------------------------------------------------
# patch parsing
# --------------------------------------------------------------------------
def parse_patch(patch_text):
    """Unified diff -> [{path, is_new, hunks:[{pre_start, pre_lines, post_lines}]}]."""
    files, cur = [], None
    for line in patch_text.splitlines():
        if line.startswith("--- "):
            if cur and cur["hunks"]:
                files.append(cur)
            src = line[4:].strip()
            cur = {"src": src, "dst": None, "hunks": [], "is_new": src == "/dev/null"}
        elif line.startswith("+++ ") and cur is not None:
            cur["dst"] = line[4:].strip()
            if cur["dst"].startswith("b/"):
                cur["dst"] = cur["dst"][2:]
        elif cur is not None and line.startswith("@@"):
            m = HUNK_RE.match(line)
            if m:
                pre_start = int(m.group(1))
                pre_cnt = int(m.group(2) or 1)
                hunk = {"pre_start": pre_start, "pre_lines": [], "post_lines": [],
                        "pre_cnt": pre_cnt, "n_ctx": 0}
                cur["hunks"].append(hunk)
            else:
                hunk = None
        elif cur is not None and cur["hunks"]:
            hunk = cur["hunks"][-1]
            if line.startswith(" ") or (line == "" and cur["hunks"]):
                # '' = normalized empty context line (trailing space stripped)
                hunk["pre_lines"].append(line[1:])
                hunk["post_lines"].append(line[1:])
            elif line.startswith("-"):
                hunk["pre_lines"].append(line[1:])
            elif line.startswith("+"):
                hunk["post_lines"].append(line[1:])
            # '\' (binary marker) is ignored
    if cur and cur["hunks"]:
        files.append(cur)
    for f in files:
        f["path"] = f["dst"]
        f.pop("src", None)
        f.pop("dst", None)
        # new file: either /dev/null old side, or a hunk starting at line 0
        # with no pre-image (SWE-bench-style patches use a/ + b/ even for
        # brand-new files, so /dev/null detection alone is not enough)
        f["is_new"] = f["is_new"] or any(
            h["pre_start"] == 0 and not h["pre_lines"] for h in f["hunks"])
    return files


def enclosing_symbol(file_lines, line_no):
    """Nearest def/class at or above line_no (1-based), scanning up 80 lines."""
    for i in range(min(line_no - 1, len(file_lines) - 1),
                   max(line_no - 81, -1), -1):
        m = SYMBOL_RE.match(file_lines[i])
        if m and len(file_lines[i]) - len(file_lines[i].lstrip()) <= 12:
            return f"{m.group(1)} {m.group(2)}", i + 1
    return None, None


def keywords_for(patch_files, repo_root):
    """Gold-derived triage keywords: enclosing symbols first, then tokens."""
    kws = []
    for f in patch_files:
        if f["is_new"]:
            for h in f["hunks"]:
                for ln in h["post_lines"]:
                    m = SYMBOL_RE.match(ln)
                    if m and m.group(1) == "def":
                        kws.append(m.group(2))
        else:
            full = os.path.join(repo_root, f["path"])
            lines = []
            if os.path.isfile(full):
                try:
                    with open(full, encoding="utf-8", errors="ignore") as fh:
                        lines = fh.read().splitlines()
                except OSError:
                    lines = []
            for h in f["hunks"]:
                sym, _ = enclosing_symbol(lines, h["pre_start"])
                if sym:
                    kws.append(sym.split()[-1])
    kws = [k for k in kws if k and k not in STOP]
    seen, out = set(), []
    for k in kws:
        if k not in seen:
            seen.add(k)
            out.append(k)
        if len(out) == 3:
            break
    if not out:  # fall back to distinctive tokens from added lines
        toks = {}
        for f in patch_files:
            for h in f["hunks"]:
                for ln in h["post_lines"]:
                    for t in TOKEN_RE.findall(ln):
                        if t not in STOP and t.lower() not in {"the", "and", "for", "with"}:
                            toks[t] = toks.get(t, 0) + 1
        out = [t for t, _ in sorted(toks.items(), key=lambda x: (-x[1], x[0]))][:3]
    return out or ["bug"]


# --------------------------------------------------------------------------
# snapshot helpers
# --------------------------------------------------------------------------
def unpack_snapshot(instance_id, tmp_base):
    tgz = os.path.join(SNAPS, f"{instance_id}.tgz")
    if not os.path.isfile(tgz):
        raise FileNotFoundError(tgz)
    d = os.path.join(tmp_base, instance_id)
    with tarfile.open(tgz, "r:gz") as tf:
        tf.extractall(d, filter="data")
    entries = os.listdir(d)
    if len(entries) == 1 and os.path.isdir(os.path.join(d, entries[0])):
        return os.path.join(d, entries[0])
    return d


def workspace_layout(repo_root, max_entries=150):
    """find . -maxdepth 3 equivalent, excluding .git/pycache, sorted."""
    skip = {".git", "__pycache__", ".pytest_cache", "node_modules"}
    entries = ["."]
    for root, dirs, fs in os.walk(repo_root):
        rel = os.path.relpath(root, repo_root)
        depth = 0 if rel == "." else rel.count(os.sep) + 1
        dirs[:] = sorted(d for d in dirs if d not in skip)
        if depth >= 2:
            continue
        entries.extend(os.path.join(rel, d) if rel != "." else d for d in dirs)
        entries.extend(sorted(fs)[:200] and
                       [os.path.join(rel, f) if rel != "." else f for f in sorted(fs)])
    entries = sorted(e.replace(os.sep, "/") for e in entries if e != ".")
    return "\n".join(entries[:max_entries])


def harness_read(repo_root, path, start, end):
    """Simulate read_file: 1-based [start, end], capped 150 lines / 10k chars."""
    full = os.path.join(repo_root, path)
    if not os.path.isfile(full):
        return json.dumps({"status": "error", "error": f"file not found: {path}"})
    with open(full, encoding="utf-8", errors="ignore") as fh:
        lines = fh.read().splitlines()
    if not lines:
        return json.dumps({"status": "ok", "filepath": path,
                           "start_line": 1, "end_line": 0,
                           "total_lines": 0, "content": ""})
    start, end = max(1, min(start, len(lines))), min(len(lines), end)
    chunk = lines[start - 1:end]
    total = len(chunk)
    chunk = chunk[:READ_MAX_LINES]
    text = "\n".join(chunk)
    truncated = False
    if len(text) > READ_MAX_CHARS:
        text = text[:READ_MAX_CHARS]
        truncated = True
    out = {"status": "ok", "filepath": path, "start_line": start,
           "end_line": start + len(chunk) - 1, "total_lines": len(lines),
           "content": text}
    if truncated or total > READ_MAX_LINES:
        out["is_truncated"] = True
    return json.dumps(out)


def run_triage(repo_root, kws):
    """Run the shipped triage script in-process, with os.path.relpath
    normalized to forward slashes so the output is byte-identical to what
    it would be inside the Linux container (where /workspace actually runs).
    Post-processing the printed text is NOT safe: LINE HITS also contains
    source-code lines where backslashes are legit.
    """
    import contextlib
    import io
    import runpy
    prev_relpath, prev_argv = os.path.relpath, sys.argv
    prev_root = os.environ.get("TRIAGE_ROOT")
    os.path.relpath = lambda *a, **k: prev_relpath(*a, **k).replace(os.sep, "/")
    os.environ["TRIAGE_ROOT"] = repo_root
    sys.argv = ["t.py"] + kws
    buf = io.StringIO()
    try:
        with contextlib.redirect_stdout(buf), \
                contextlib.redirect_stderr(io.StringIO()):
            runpy.run_path(TRIAGE, run_name="__main__")
    except Exception as e:  # noqa: BLE001 - trajectory must always complete
        return f"(triage helper failed: {e})"
    finally:
        os.path.relpath, sys.argv = prev_relpath, prev_argv
        if prev_root is None:
            os.environ.pop("TRIAGE_ROOT", None)
        else:
            os.environ["TRIAGE_ROOT"] = prev_root
    return buf.getvalue()


# --------------------------------------------------------------------------
# trajectory assembly
# --------------------------------------------------------------------------
def triage_command(kws):
    with open(TRIAGE, encoding="utf-8") as fh:
        body = fh.read()
    return (f"cat > /tmp/t.py <<'TRIAGE'\n{body}TRIAGE\n"
            f"python3 /tmp/t.py " + " ".join(kws))


def deterministic_seconds(task_id, lo, hi):
    h = int(hashlib.md5(task_id.encode()).hexdigest()[:8], 16)
    return lo + (h % 1000) / 1000.0 * (hi - lo)


def initial_user_prompt(task, layout):
    parts = [
        f"Task {task['instance_id']} — repository {task['repo']} at "
        f"commit {task['base_commit']} (working copy mounted at /workspace).",
        "<problem_statement>",
        task["problem_statement"].strip(),
        "</problem_statement>",
    ]
    if task.get("hints_text", "").strip():
        parts += ["<hints>", task["hints_text"].strip(), "</hints>"]
    parts += [
        f"<budget>\n{BUDGET}\n</budget>",
        "<environment_rules>",
        ENV_RULES,
        "</environment_rules>",
        "<workspace_layout>",
        layout,
        "</workspace_layout>",
        "Begin by running triage, then locate, fix, test, and submit.",
    ]
    return "\n\n".join(parts)


def build_messages(task, repo_root):
    """Return (messages, metrics)."""
    msg = []
    metrics = {"simulated_outputs": [], "real_outputs": []}
    call = 0

    def act(content, name, args, resp, real):
        nonlocal call
        call += 1
        if name in ("edit_file", "write_file"):
            metrics.setdefault("first_edit_call", call)
        msg.append({"role": "assistant", "content": content,
                    "tool_calls": [{"name": name, "arguments": args}]})
        msg.append({"role": "tool", "name": name, "content": resp})
        (metrics["real_outputs"] if real else metrics["simulated_outputs"]).append(
            f"call {call}: {name}")

    patch_files = parse_patch(task["patch"])
    test_files = parse_patch(task["test_patch"])

    # 1. triage (real output)
    kws = keywords_for(patch_files, repo_root)
    triage_out = run_triage(repo_root, kws)
    act("Running triage to locate the relevant module.", "run_command",
        {"command": triage_command(kws)},
        json.dumps({"status": "ok", "exit_code": 0, "stdout": triage_out}),
        real=True)

    # 2. reads (real content) — existing changed files only
    files_read = 0
    for f in patch_files:
        if f["is_new"]:
            continue
        if not os.path.isfile(os.path.join(repo_root, f["path"])):
            continue
        full = os.path.join(repo_root, f["path"])
        with open(full, encoding="utf-8", errors="ignore") as fh:
            lines = fh.read().splitlines()
        h = f["hunks"][0]
        sym, sym_line = enclosing_symbol(lines, h["pre_start"])
        start = max(1, (sym_line or h["pre_start"]) - 15)
        end = min(len(lines), h["pre_start"] + len(h["pre_lines"]) + 15)
        act(f"Reading {f['path']} around the likely defect.", "read_file",
            {"file_path": f"/workspace/{f['path']}",
             "start_line": start, "end_line": end},
            harness_read(repo_root, f["path"], start, end), real=True)
        files_read += 1
        if files_read >= 4:
            break

    # 3. edits / writes (simulated success, gold content)
    edits = 0
    for f in patch_files:
        if f["is_new"]:
            content = "\n".join(
                ln for h in f["hunks"] for ln in h["post_lines"])
            act(f"Creating {f['path']}.", "write_file",
                {"file_path": f"/workspace/{f['path']}", "content": content},
                json.dumps({"status": "ok", "filepath": f["path"],
                            "bytes_written": len(content.encode())}),
                real=False)
            edits += 1
        else:
            full = os.path.join(repo_root, f["path"])
            src = ""
            verified = True
            if os.path.isfile(full):
                with open(full, encoding="utf-8", errors="ignore") as fh:
                    src = fh.read()
            for i, h in enumerate(f["hunks"]):
                old = "\n".join(h["pre_lines"])
                new = "\n".join(h["post_lines"])
                if old and old not in src:
                    verified = False
                    metrics["old_string_verified"] = False
                act(f"Applying the fix in {f['path']}"
                    + (f" (hunk {i + 1})" if len(f["hunks"]) > 1 else ""),
                    "edit_file",
                    {"file_path": f"/workspace/{f['path']}",
                     "old_string": old, "new_string": new},
                    json.dumps({"status": "ok", "filepath": f["path"],
                                "occurrences": 1, "strategy": "exact",
                                "is_truncated": False}),
                    real=False)
                edits += 1
    metrics.setdefault("old_string_verified", True)
    metrics["files_read"] = files_read
    metrics["edits"] = edits
    if "first_edit_call" not in metrics:
        metrics["first_edit_call"] = None

    # 4. targeted test (simulated pass).
    #    CRITICAL fidelity rule: at runtime the agent can only execute tests
    #    that EXIST in the snapshot — hidden test files from test_patch are
    #    applied later in container B. So prefer test files present in the
    #    workspace (test-patch files if pre-existing, else keyword matches
    #    under tests/); fall back to an import sanity check of the changed
    #    module. Test count is the REAL count of def test_ in that file.
    test_files_present = [
        t["path"] for t in test_files
        if os.path.isfile(os.path.join(repo_root, t["path"]))]
    if not test_files_present:
        kwset = set(kws)
        cand = []
        for root, dirs, fs in os.walk(repo_root):
            dirs[:] = [d for d in dirs
                       if d not in {".git", "__pycache__", "node_modules"}]
            if not any(p in {"tests", "test", "testing"}
                       for p in os.path.relpath(root, repo_root)
                       .replace(os.sep, "/").split("/")):
                continue
            bns = [os.path.basename(f["path"]).replace(".py", "")
                   for f in patch_files]
            for fn in sorted(fs):
                if fn.startswith("test_") and fn.endswith(".py"):
                    rel = os.path.relpath(os.path.join(root, fn),
                                          repo_root).replace(os.sep, "/")
                    if any(k in rel for k in kwset) or \
                            any(bn and bn in fn for bn in bns):
                        cand.append(rel)
        test_files_present = sorted(cand)[:1]
    if test_files_present:
        tf = test_files_present[0]
        with open(os.path.join(repo_root, tf), encoding="utf-8",
                  errors="ignore") as fh:
            n_tests = sum(1 for ln in fh.read().splitlines()
                          if re.match(r"\s*def (test_\w+)", ln))
        out = "." * max(1, min(20, n_tests)) + f"\n{n_tests} passed in "
        out += f"{deterministic_seconds(task['instance_id'], 0.4, 6.0):.2f}s"
        act("Running the targeted test file.", "run_command",
            {"command": f"python3 -m pytest /workspace/{tf} -x -q"},
            json.dumps({"status": "ok", "exit_code": 0, "stdout": out}),
            real=False)
    else:
        mod = patch_files[0]["path"].replace(".py", "").replace("/", ".")
        act("Sanity-checking the changed module imports cleanly.",
            "run_command",
            {"command": f"python3 -c \"import {mod}\""},
            json.dumps({"status": "ok", "exit_code": 0, "stdout": ""}),
            real=False)

    # 5. submit (real numbers)
    act("Submitting the patch.", "submit_patch", {},
        json.dumps({"status": "ok", "patch_size": len(task["patch"].encode()),
                    "files_changed": len(patch_files)}),
        real=True)

    # 6. final summary
    primary = patch_files[0]["path"]
    msg.append({"role": "assistant",
                "content": f"Fixed the issue in {primary}: applied the minimal "
                           f"change, verified the targeted test passes, and "
                           f"submitted the patch."})

    metrics["tool_calls"] = call
    metrics["patch_chars"] = len(task["patch"])
    return msg, metrics


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="train", choices=["train", "validation", "all"])
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--ids", nargs="*", default=None)
    args = ap.parse_args()

    with open(SPLIT, encoding="utf-8") as f:
        split = json.load(f)
    key = {"train": "dev", "validation": "val"}.get(args.split)
    allowed = set(split[key]) if key \
        else set(split["dev"]) | set(split["val"])
    if args.ids:
        allowed &= set(args.ids)

    os.makedirs(OUT, exist_ok=True)
    stats = {}
    tmp_base = tempfile.mkdtemp(prefix="traj_")
    try:
        with open(TASKS, encoding="utf-8") as f:
            tasks = [json.loads(l) for l in f if l.strip()]
        tasks = [t for t in tasks if t["instance_id"] in allowed]
        if args.limit:
            tasks = tasks[:args.limit]
        for t in tasks:
            repo_root = None
            try:
                repo_root = unpack_snapshot(t["instance_id"], tmp_base)
                layout = workspace_layout(repo_root)
                msgs, metrics = build_messages(t, repo_root)
            except Exception as e:  # noqa: BLE001
                print(f"FAIL {t['instance_id']}: {e}", file=sys.stderr)
                stats[t["instance_id"]] = {"error": str(e)}
                continue
            finally:
                if repo_root:
                    parent = os.path.dirname(repo_root)
                    if parent == os.path.join(tmp_base, t["instance_id"]):
                        shutil.rmtree(parent, ignore_errors=True)
            rec = {"task_id": t["instance_id"], "repo": t["repo"],
                   "split": "train" if t["instance_id"] in set(split["dev"])
                   else "validation",
                   "source": "oracle_dev",
                   "metrics": metrics, "messages": msgs}
            with open(os.path.join(OUT, f"{t['instance_id']}.json"), "w",
                      encoding="utf-8") as f:
                json.dump(rec, f, ensure_ascii=False, indent=1)
            stats[t["instance_id"]] = metrics
            print(f"ok   {t['instance_id']}: {metrics['tool_calls']} calls, "
                  f"{metrics['files_read']} reads, {metrics['edits']} edits")
    finally:
        shutil.rmtree(tmp_base, ignore_errors=True)

    ok = {k: v for k, v in stats.items() if "error" not in v}
    with open(os.path.join(OUT, "stats.json"), "w", encoding="utf-8") as f:
        json.dump({
            "n": len(ok), "errors": {k: v["error"] for k, v in stats.items()
                                     if "error" in v},
            "avg_tool_calls": sum(v["tool_calls"] for v in ok.values()) / max(1, len(ok)),
            "avg_first_edit_call": sum(v["first_edit_call"] or 99 for v in ok.values()) / max(1, len(ok)),
            "unverified_old_strings": sum(1 for v in ok.values()
                                          if not v.get("old_string_verified", True)),
        }, f, indent=1)
    print(f"\nwrote {len(ok)} trajectories -> {OUT} "
          f"(errors: {len(stats) - len(ok)})")


if __name__ == "__main__":
    main()
