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
import difflib
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import tarfile
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
PIPE = os.path.dirname(HERE)                       # gemma4-swe/
PROJ = os.path.dirname(PIPE)                       # project root
TASKS = os.path.join(PROJ, "gemma-4-developer-agent", "tasks.jsonl")
SNAPS = os.path.join(PROJ, "gemma-4-developer-agent", "snapshots")
SPLIT = os.path.join(PROJ, "local_verify", "split.json")
SYSTEM_MD = os.path.join(PROJ, "submissions", "submission_3", "prompts",
                         "system.md")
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


ISSUE_STOP = STOP | {
    "This", "That", "When", "With", "From", "Have", "Been", "Will", "Fix",
    "Fixes", "Issue", "Type", "Other", "Description", "Checklist", "Bug",
    "Feature", "Documentation", "Tests", "Code", "File", "Files", "Line",
    "Lines", "Change", "Changes", "Added", "Using", "Used", "Only", "Also",
    "Into", "Over", "After", "Before", "Should", "Would", "Could", "Please",
    "Thanks", "https", "http", "github", "rich", "fastapi", "requests",
    "httpx", "python", "True", "False",
}


def issue_tokens(text):
    """Identifiers copied from the issue, longest first, stopwords removed."""
    seen, out = set(), []
    for tok in TOKEN_RE.findall(text or ""):
        if tok in ISSUE_STOP or tok.lower() in {s.lower() for s in ISSUE_STOP}:
            continue
        if tok not in seen:
            seen.add(tok)
            out.append(tok)
    return out


def issue_grep_term(task, plan, repo_root):
    """An issue word whose grep hit sits on the gold edit.

    Training used to grep the function wrapped around the patch. The model
    then searched that kind of symbol at inference and opened the wrong
    function. The word has to come from the issue and show up in the first
    20 grep hits, next to the edit.
    """
    statement = (task.get("problem_statement") or "") + "\n" + (
        task.get("hints_text") or "")
    path = os.path.join(repo_root, plan["path"])
    try:
        lines = open(path, encoding="utf-8", errors="replace").read().splitlines()
    except OSError:
        return None, ""
    target = (plan["start"] + plan["end"]) // 2
    span = "\n".join(lines[plan["start"] - 1:plan["end"]])
    ranked = []
    for tok in issue_tokens(statement):
        hits = [i + 1 for i, ln in enumerate(lines) if tok in ln]
        if not hits:
            continue
        dist = min(abs(h - target) for h in hits)
        if dist > 30:
            continue
        in_span = 0 if tok in span or tok in plan["old"] else 1
        ranked.append((in_span, dist, len(hits), -len(tok), tok))
    ranked.sort()
    for _, _, _, _, tok in ranked:
        stdout = run_grep(repo_root, tok)
        nums = [int(m.group(1)) for m in re.finditer(
            rf"^\./{re.escape(plan['path'])}:(\d+):", stdout, re.M)]
        if not nums:
            continue
        anchor = min(nums, key=lambda h: min(abs(h - plan["start"]), abs(h - plan["end"])))
        if min(abs(anchor - plan["start"]), abs(anchor - plan["end"])) > 30:
            continue
        new_start = min(plan["start"], max(1, anchor - 2))
        new_end = max(plan["end"], anchor + 2)
        if new_end - new_start + 1 <= 40:
            return tok, stdout
    return None, ""


def parse_grep_hits(stdout):
    hits = []
    for line in (stdout or "").splitlines():
        m = re.match(r"^\./([^:]+):(\d+):(.*)$", line)
        if m:
            hits.append((m.group(1), int(m.group(2)), m.group(3)))
    return hits


def hit_score(path, text, toks):
    """How many issue words are visible in this grep row. Longer words count more."""
    blob = f"{path} {text}".lower()
    path_l = path.lower()
    score = 0
    matched = []
    for tok in toks:
        low = tok.lower()
        if low in blob:
            score += len(tok)
            matched.append(tok)
            if low in path_l:
                score += len(tok)
    return score, matched


def gold_hit(plan, hit):
    path, line, _text = hit
    if path != plan["path"]:
        return False
    return min(abs(line - plan["start"]), abs(line - plan["end"])) <= 30


def best_visible_hit(hits, plan, toks):
    """The row that shares the most issue words, when that row is the gold line."""
    if not hits:
        return None
    scored = []
    for i, hit in enumerate(hits):
        score, matched = hit_score(hit[0], hit[2], toks)
        scored.append((score, i, hit, matched))
    max_score = max(s[0] for s in scored)
    first_best = min((s for s in scored if s[0] == max_score), key=lambda s: s[1])
    if not gold_hit(plan, first_best[2]) or first_best[0] <= 0:
        return None
    return {
        "line": first_best[2][1],
        "path": first_best[2][0],
        "why": first_best[3][0] if first_best[3] else "",
        "not_first": first_best[1] != 0,
    }


def choosing_stdout(repo_root, plan, term, toks):
    """Repo grep whose unique best hit is the gold line, even if it is not first."""
    if not term or not re.fullmatch(r"[A-Za-z_]\w*", term):
        return None
    stdout = run_grep(repo_root, term)
    picked = best_visible_hit(parse_grep_hits(stdout), plan, toks)
    if not picked:
        return None
    picked["stdout"] = stdout
    picked["command"] = f"grep -RIn --include='*.py' -e '{term}' . | head -20"
    return picked


def file_choosing_stdout(repo_root, plan, term, toks):
    """Same word, one file. Used when the gold line is past the first 20 repo hits.

    The file has to already appear in those 20 hits, so the path is visible.
    """
    if not term or not re.fullmatch(r"[A-Za-z_]\w*", term):
        return None
    wide = run_grep(repo_root, term)
    if f"./{plan['path']}:" not in wide:
        return None
    import subprocess
    proc = subprocess.run(
        ["grep", "-nF", "-e", term, "./" + plan["path"]],
        cwd=repo_root, capture_output=True, text=True, errors="replace",
    )
    lines = (proc.stdout or "").splitlines()[:20]
    hits = []
    for line in lines:
        m = re.match(r"^(\d+):(.*)$", line)
        if m:
            hits.append((plan["path"], int(m.group(1)), m.group(2)))
    stdout = "\n".join(lines)
    picked = best_visible_hit(hits, plan, toks)
    if not picked:
        return None
    picked["stdout"] = stdout
    picked["wide"] = wide
    picked["command"] = f"grep -n -e '{term}' ./{plan['path']} | head -20"
    return picked


def terms_near_edit(repo_root, plan, toks):
    path = os.path.join(repo_root, plan["path"])
    try:
        lines = open(path, encoding="utf-8", errors="replace").read().splitlines()
    except OSError:
        return []
    lo = max(0, plan["start"] - 31)
    hi = min(len(lines), plan["end"] + 30)
    window = "\n".join(lines[lo:hi]).lower()
    path_l = plan["path"].lower()
    return [tok for tok in toks if tok.lower() in window or tok.lower() in path_l]


def landing_search(repo_root, plan, term):
    """A grep whose first 20 hits include the gold line.

    The word has to already be in the file. A word the patch adds, such as
    isatty or BrokenPipe, does not land, and a later search uses one that does.
    """
    if not term or not re.fullmatch(r"[A-Za-z_]\w*", term):
        return None
    stdout = run_grep(repo_root, term)
    hits = parse_grep_hits(stdout)
    try:
        file_len = sum(1 for _ in open(os.path.join(repo_root, plan["path"]),
                                        encoding="utf-8", errors="replace"))
    except OSError:
        file_len = 10**9

    def near(hit):
        if hit[0] != plan["path"]:
            return False
        if file_len <= 80:
            return True
        return min(abs(hit[1] - plan["start"]), abs(hit[1] - plan["end"])) <= 30

    good = [h for h in hits if near(h)]
    if not good:
        return None
    hit = min(good, key=lambda h: min(abs(h[1] - plan["start"]), abs(h[1] - plan["end"])))
    return {
        "term": term,
        "stdout": stdout,
        "line": hit[1],
        "path": hit[0],
        "not_first": bool(hits) and (hits[0][0] != hit[0] or hits[0][1] != hit[1]),
        "command": f"grep -RIni --include='*.py' -e '{term}' . | head -20",
    }


def fit_chosen_line(repo_root, plan, line):
    """Widen the read so it contains the chosen grep line and the old string."""
    path = os.path.join(repo_root, plan["path"])
    try:
        lines = open(path, encoding="utf-8", errors="replace").read().splitlines()
    except OSError:
        return None
    n = len(lines)
    if n <= 80 and plan["old"] in "\n".join(lines):
        out = dict(plan)
        out["start"], out["end"], out["anchor"] = 1, n, line
        return out
    start = min(plan["start"], max(1, line - 12))
    end = max(plan["end"], min(n, line + 12))
    if end - start + 1 > 50:
        if plan["start"] <= line <= plan["end"]:
            start, end = plan["start"], plan["end"]
        else:
            return None
    window = "\n".join(lines[start - 1:end])
    if plan["old"] not in window:
        return None
    out = dict(plan)
    out["start"], out["end"], out["anchor"] = start, end, line
    return out


def anchoring_stdout(repo_root, plan, term):
    """Grep output for term when a hit lands inside the gold window."""
    if not term or not re.fullmatch(r"[A-Za-z_]\w*", term):
        return ""
    stdout = run_grep(repo_root, term)
    nums = [int(m.group(1)) for m in re.finditer(
        rf"^\./{re.escape(plan['path'])}:(\d+):", stdout, re.M)]
    if not nums:
        return ""
    anchor = min(nums, key=lambda h: min(abs(h - plan["start"]), abs(h - plan["end"])))
    if min(abs(anchor - plan["start"]), abs(anchor - plan["end"])) > 30:
        return ""
    new_start = min(plan["start"], max(1, anchor - 2))
    new_end = max(plan["end"], anchor + 2)
    if new_end - new_start + 1 > 40:
        return ""
    return stdout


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


def deterministic_seconds(task_id, lo, hi):
    h = int(hashlib.md5(task_id.encode()).hexdigest()[:8], 16)
    return lo + (h % 1000) / 1000.0 * (hi - lo)


PY_PATH_RE = re.compile(r"(?:[\w.-]+/)+[\w.-]+\.py|(?<![\w./])[\w.-]+\.py")


def harness_user_prompt(task, layout):
    """Match swegemma.harness.agent_runner task prompt headings."""
    hints = (task.get("hints_text") or "").strip()
    parts = [
        f"You are evaluating a software engineering task for repository {task['repo']}.\n\n"
        f"Problem Statement:\n{task['problem_statement'].strip()}\n",
    ]
    if hints:
        parts.append(f"## Hints:\n{hints}\n")
    parts.append(
        "## Task Budget (Session terminates when any budget is exhausted)\n"
        "- Time allowance: 4.5 minutes\n"
        "- Tool calls allowance: 60 calls\n"
        "- Max loop iterations: 100 turns\n"
    )
    parts.append(
        "## Execution Environment Rules\n"
        "- Single command timeout: 120 seconds (commands exceeding this fail without ending the session)\n"
        "- Command output limit: 5000 characters\n"
        "- File view limit: 150 lines per read_file call\n"
        "- File character limit: 10000 characters per read_file call\n"
        "- Environment is offline (no network/PyPI access). All repository and test dependencies are ALREADY pre-installed. Do NOT attempt to run pip install or download packages.\n"
    )
    parts.append(
        "## Instructions:\n"
        "0. All source code is under `/workspace`. Do NOT search outside `/workspace` (e.g. `/usr/`, `/wheels/`, system site-packages). If imports fail, the issue is in the source code under `/workspace`, not in missing system packages.\n"
        "1. Analyze the problem statement and any provided hints carefully to identify all requested script paths, CLI subcommands, or Python modules.\n"
        "2. Inspect existing codebase conventions and test files before making edits.\n"
        "3. Verify your implementation using targeted tests or inline assertions before submitting.\n"
        "4. Call submit_patch only after your implementation is complete and verified.\n"
        "5. As your final action, you must return a text-only response reporting your completion to terminate the session.\n"
        "## Code Intelligence Tools\n"
        "This repository has pre-built code graph and embedding data indexed by dotted symbol path (e.g. `pkg.module.Class.method`). Use these tools for fast, targeted navigation:\n"
        "- `search_similar_code(query)`: Find functions/classes with similar precomputed embeddings given a symbol name (e.g. `pkg.module.Class.method`, `Class.method`, or `func_name`).\n"
        "- `get_code_neighbors(node)`: Find callers and callees of a symbol node (e.g. `pkg.module.Class.method` or `Class.method`).\n"
        "- `get_code_subgraph(nodes)`: Get the induced call subgraph connecting a list of symbol nodes.\n"
    )
    if layout:
        parts.append(
            "## Workspace Layout\n"
            "The repository is located at `/workspace`. Here is the directory tree (up to 3 levels):\n"
            "```\n" + layout + "\n```\n"
        )
    return "\n".join(parts)


def named_py_files(task, repo_root):
    text = (task.get("problem_statement") or "") + "\n" + (task.get("hints_text") or "")
    found = []
    for raw in PY_PATH_RE.findall(text):
        rel = raw[2:] if raw.startswith("./") else raw
        if os.path.isfile(os.path.join(repo_root, rel)) and rel not in found:
            found.append(rel)
    return found


def run_grep(repo_root, symbol):
    import subprocess
    proc = subprocess.run(
        ["grep", "-RIniF", "--include=*.py", "-e", symbol, "."],
        cwd=repo_root, capture_output=True, text=True, errors="replace",
    )
    lines = (proc.stdout or "").splitlines()[:20]
    return "\n".join(lines)


# old + new must fit in the 768-token edit_file call.
EDIT_CHAR_CAP = 1200
ERR_IDENTICAL = json.dumps({
    "status": "error",
    "error_type": "FileEditError",
    "error_message": "No changes to apply. old_string and new_string are identical.",
})
ERR_MISSING_OLD = json.dumps({
    "error": (
        "Invoking `edit_file()` failed as the following mandatory input "
        "parameters are not present:\nold_string\nYou could retry calling this "
        "tool, but it is IMPORTANT for you to provide all the mandatory parameters."
    ),
})


def _edit_ok(src, old, new):
    return (bool(old) and old != new and src.count(old) == 1
            and len(old) + len(new) <= EDIT_CHAR_CAP)


def edit_pair(src, hunk):
    """Small unique old/new strings. Empty when the hunk cannot be grounded."""
    pre, post = hunk["pre_lines"], hunk["post_lines"]
    lines = src.splitlines()
    if not pre and not post:
        return "", ""
    if not pre:
        idx = min(max((hunk.get("pre_start") or 1) - 1, 0), len(lines))
        for pad in range(1, 4):
            ctx_b = lines[max(0, idx - pad):idx]
            ctx_a = lines[idx:idx + pad]
            old = "\n".join(ctx_b + ctx_a)
            new = "\n".join(ctx_b + post + ctx_a)
            if _edit_ok(src, old, new):
                return old, new
        return "", ""
    n = min(len(pre), len(post))
    diff_at = n
    for i in range(n):
        if pre[i] != post[i]:
            diff_at = i
            break
    for pad in range(0, 6):
        lo = max(0, diff_at - pad)
        hi = min(len(pre), max(diff_at + 1, lo + 1) + pad)
        extra = max(0, len(post) - len(pre))
        post_hi = min(len(post), lo + (hi - lo) + extra)
        old = "\n".join(pre[lo:hi])
        new = "\n".join(post[lo:post_hi] if post_hi > lo else post[lo:])
        if _edit_ok(src, old, new):
            return old, new
    old, new = "\n".join(pre), "\n".join(post)
    if _edit_ok(src, old, new):
        return old, new
    return "", ""


def read_span_for(lines, old, max_lines=40):
    """1-based window that contains old. At least 25 lines when the file allows it.

    A 5-line window taught the model the width but not the place, so it reads
    the top of the file and then edits text it never saw.
    """
    blob = "\n".join(lines)
    idx = blob.find(old)
    if idx < 0:
        return None
    start_line = blob[:idx].count("\n") + 1
    end_line = start_line + old.count("\n")
    start = max(1, start_line - 12)
    end = min(len(lines), end_line + 12)
    if end - start + 1 < 25 and len(lines) >= 25:
        end = min(len(lines), start + 24)
        start = max(1, end - 24)
    if end - start + 1 > max_lines:
        if end_line - start_line + 1 <= max_lines:
            start, end = start_line, min(len(lines), start_line + max_lines - 1)
        else:
            return None
    if old not in "\n".join(lines[start - 1:end]):
        return None
    return start, end


def align_to_grep(repo_root, plan, stdout):
    """Start the read at a line number that the grep output actually printed."""
    hits = [int(m.group(1)) for m in re.finditer(
        rf"^\./{re.escape(plan['path'])}:(\d+):", stdout, re.M)]
    path = os.path.join(repo_root, plan["path"])
    try:
        n = len(open(path, encoding="utf-8", errors="replace").read().splitlines())
    except OSError:
        return plan
    start, end = plan["start"], plan["end"]
    anchor = start
    if hits:
        anchor = min(hits, key=lambda h: min(abs(h - start), abs(h - end)))
        if min(abs(anchor - start), abs(anchor - end)) <= 30:
            start = min(start, max(1, anchor - 2))
            end = max(end, min(n, max(end, anchor + 22)))
    if end - start + 1 > 40:
        start, end = plan["start"], plan["end"]
        anchor = start
    window = "\n".join(
        open(path, encoding="utf-8", errors="replace").read().splitlines()[start - 1:end])
    if plan["old"] not in window:
        return plan
    out = dict(plan)
    out["start"], out["end"], out["anchor"] = start, end, anchor
    return out


def edit_ok_response(path, old, new):
    diff = "".join(difflib.unified_diff(
        old.splitlines(keepends=True), new.splitlines(keepends=True),
        fromfile=f"a/{path}", tofile=f"b/{path}", n=2))
    return json.dumps({
        "status": "ok", "filepath": path, "occurrences": 1,
        "strategy": "exact", "diff": diff, "is_truncated": False,
    })


def recovery_kind(task_id):
    """Rejected edits are not demonstrated.

    Half the previous set opened with a no-op or a call that omitted
    old_string. The adapter's first edit copied that call, then looped it
    until the task timed out.
    """
    return None


def apply_edits(repo_root, edits):
    """Apply grounded replacements. Returns the original file text."""
    saved = {}
    for path, old, new in edits:
        full = os.path.join(repo_root, path)
        if path not in saved:
            with open(full, encoding="utf-8", errors="ignore") as fh:
                saved[path] = fh.read()
        with open(full, encoding="utf-8", errors="ignore") as fh:
            cur = fh.read()
        if old not in cur:
            continue
        with open(full, "w", encoding="utf-8") as fh:
            fh.write(cur.replace(old, new, 1))
    return saved


def restore_files(repo_root, saved):
    for path, text in saved.items():
        with open(os.path.join(repo_root, path), "w", encoding="utf-8") as fh:
            fh.write(text)


def run_pytest(repo_root, test_file):
    try:
        proc = subprocess.run(
            ["python3", "-m", "pytest", test_file, "-x", "-q", "--tb=line",
             "-p", "no:cacheprovider"],
            cwd=repo_root, capture_output=True, text=True,
            timeout=25, errors="replace",
        )
    except (subprocess.TimeoutExpired, OSError):
        return None
    if proc.returncode != 0:
        return None
    stdout = (proc.stdout or "")[-1500:]
    return json.dumps({"status": "ok", "exit_code": 0, "stdout": stdout, "stderr": ""})


def build_messages(task, repo_root):
    """Oracle path in the harness tool schema: grep or named read, read, edit, pytest, submit."""
    with open(SYSTEM_MD, encoding="utf-8") as fh:
        system = fh.read().strip()
    msg = [{"role": "system", "content": system}]
    metrics = {"simulated_outputs": [], "real_outputs": []}
    call = 0

    def act(content, name, args, resp, real, loss=True):
        nonlocal call
        call += 1
        if loss and name in ("edit_file", "write_file"):
            metrics.setdefault("first_edit_call", call)
        assistant = {
            "role": "assistant",
            "content": content,
            "tool_calls": [{
                "id": f"call_{call}",
                "type": "function",
                "function": {"name": name, "arguments": args},
            }],
        }
        if not loss:
            assistant["loss"] = False
        msg.append(assistant)
        msg.append({
            "role": "tool",
            "name": name,
            "tool_call_id": f"call_{call}",
            "content": resp,
        })
        (metrics["real_outputs"] if real else metrics["simulated_outputs"]).append(
            f"call {call}: {name}")

    layout = "\n".join("./" + line if not line.startswith("./") else line
                        for line in workspace_layout(repo_root, max_entries=40).splitlines())
    msg.insert(1, {"role": "user", "content": harness_user_prompt(task, layout)})

    patch_files = parse_patch(task["patch"])
    test_files = parse_patch(task["test_patch"])
    kws = keywords_for(patch_files, repo_root)
    gold_paths = [f["path"] for f in patch_files if not f["is_new"]
                  and os.path.isfile(os.path.join(repo_root, f["path"]))]
    named = named_py_files(task, repo_root)

    plans = []
    dropped = 0
    for f in patch_files:
        if f["is_new"] or len(plans) >= 4:
            continue
        full = os.path.join(repo_root, f["path"])
        if not os.path.isfile(full):
            continue
        with open(full, encoding="utf-8", errors="ignore") as fh:
            src = fh.read()
        lines = src.splitlines()
        for h in f["hunks"]:
            if len(plans) >= 4:
                break
            old, new = edit_pair(src, h)
            span = read_span_for(lines, old) if old else None
            if not span:
                dropped += 1
                continue
            plans.append({
                "path": f["path"], "old": old, "new": new,
                "start": span[0], "end": span[1],
            })
    new_files = [f for f in patch_files if f["is_new"]][:1]
    metrics["dropped_hunks"] = dropped
    metrics["recovery"] = None
    if not plans and not new_files:
        metrics["error"] = "no grounded edit"
        metrics["tool_calls"] = 0
        metrics["files_read"] = 0
        metrics["edits"] = 0
        metrics["first_edit_call"] = None
        return None, metrics

    files_read = 0
    seen = set()

    def ensure_read(plan):
        nonlocal files_read
        key = (plan["path"], plan["start"], plan["end"])
        if key in seen:
            return
        line = plan.get("anchor", plan["start"])
        why = plan.get("why")
        sentence = (f"Opening {plan['path']} at line {line}. It matches {why}."
                    if why else f"Reading {plan['path']} at line {line}.")
        act(sentence, "read_file",
            {"filepath": plan["path"], "start_line": plan["start"],
             "end_line": plan["end"]},
            harness_read(repo_root, plan["path"], plan["start"], plan["end"]),
            real=True)
        seen.add(key)
        files_read += 1

    if plans:
        statement = (task.get("problem_statement") or "") + "\n" + (
            task.get("hints_text") or "")
        toks = issue_tokens(statement)
        near = terms_near_edit(repo_root, plans[0], toks)
        chosen = None
        for tok in sorted(near, key=len, reverse=True)[:12]:
            chosen = landing_search(repo_root, plans[0], tok)
            if chosen:
                break
        if chosen is None:
            low = statement.lower()
            for kw in kws:
                if kw.lower() in low:
                    chosen = landing_search(repo_root, plans[0], kw)
                    if chosen:
                        break
        miss = None
        if chosen:
            title = (task.get("problem_statement") or "").strip().splitlines()[:1]
            title = title[0] if title else ""
            skip = {"textualize", "issues", "issue", "docstrings", "latest",
                    "black", "default", "changelog", "contributors"}
            pool = [t for t in issue_tokens(title)
                    if t != chosen["term"] and t.lower() not in skip and len(t) >= 4]
            if not pool:
                pool = [t for t in toks
                        if t != chosen["term"] and t.lower() not in skip and len(t) >= 4]
            for tok in sorted(pool, key=len, reverse=True):
                if landing_search(repo_root, plans[0], tok):
                    continue
                stdout = run_grep(repo_root, tok)
                if stdout.strip():
                    miss = (tok, stdout)
                    break
        if chosen:
            window = fit_chosen_line(repo_root, plans[0], chosen["line"])
            if window:
                plans[0] = window
                plans[0]["why"] = chosen["term"]
                if miss:
                    act(f"Searching for {miss[0]} from the issue.", "run_command",
                        {"command": f"grep -RIni --include='*.py' -e '{miss[0]}' . | head -20"},
                        json.dumps({"status": "ok", "stdout": miss[1],
                                    "stderr": "", "exit_code": 0}),
                        real=True)
                    act(f"Those files do not match {chosen['term']}. "
                        f"Searching for {chosen['term']}.", "run_command",
                        {"command": chosen["command"]},
                        json.dumps({"status": "ok", "stdout": chosen["stdout"],
                                    "stderr": "", "exit_code": 0}),
                        real=True)
                    metrics["second_search"] = True
                else:
                    act(f"Searching for {chosen['term']} from the issue.",
                        "run_command",
                        {"command": chosen["command"]},
                        json.dumps({"status": "ok", "stdout": chosen["stdout"],
                                    "stderr": "", "exit_code": 0}),
                        real=True)
                metrics["grep_term"] = chosen["term"]
                metrics["picked_not_first"] = bool(chosen["not_first"])
        metrics["recovery"] = None
        for plan in plans:
            ensure_read(plan)
            act(f"Applying the fix in {plan['path']}.", "edit_file",
                {"filepath": plan["path"], "old_string": plan["old"],
                 "new_string": plan["new"]},
                edit_ok_response(plan["path"], plan["old"], plan["new"]),
                real=False)

    edits = len(plans)
    for f in new_files:
        content = "\n".join(ln for h in f["hunks"] for ln in h["post_lines"])
        if not content or len(content) > EDIT_CHAR_CAP:
            continue
        act(f"Creating {f['path']}.", "write_file",
            {"filepath": f["path"], "content": content},
            json.dumps({"status": "ok", "filepath": f["path"],
                        "bytes_written": len(content.encode())}),
            real=False)
        edits += 1
    metrics["old_string_verified"] = True
    metrics["files_read"] = files_read
    metrics["edits"] = edits
    if "first_edit_call" not in metrics:
        metrics["first_edit_call"] = None
    if edits == 0:
        metrics["error"] = "no grounded edit"
        metrics["tool_calls"] = call
        return None, metrics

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
                    if any(k in rel for k in kwset) or any(bn and bn in fn for bn in bns):
                        cand.append(rel)
        test_files_present = sorted(cand)[:1]
    pytest_resp = None
    tf = test_files_present[0] if test_files_present else None
    if tf and plans:
        saved = apply_edits(
            repo_root, [(p["path"], p["old"], p["new"]) for p in plans])
        try:
            pytest_resp = run_pytest(repo_root, tf)
        finally:
            restore_files(repo_root, saved)
    if pytest_resp and tf:
        act("Running the targeted test file.", "run_command",
            {"command": f"python3 -m pytest {tf} -x -q"},
            pytest_resp, real=True)
        metrics["pytest"] = "real_pass"
    else:
        metrics["pytest"] = "omitted"

    act("Submitting the patch.", "submit_patch", {},
        json.dumps({"status": "ok", "patch_size": len(task["patch"].encode()),
                    "files_changed": len(patch_files)}),
        real=True)

    primary = plans[0]["path"] if plans else new_files[0]["path"]
    if metrics["recovery"]:
        summary = (f"The first edit in {primary} was rejected. Applied one "
                   f"small change and submitted the patch.")
    elif metrics["pytest"] == "real_pass":
        summary = (f"Fixed the issue in {primary}: applied one small edit, "
                   f"the targeted test passed, and submitted the patch.")
    else:
        summary = (f"Fixed the issue in {primary}: applied one small edit "
                   f"and submitted the patch.")
    msg.append({"role": "assistant", "content": summary})

    metrics["tool_calls"] = call
    metrics["patch_chars"] = len(task["patch"])
    return msg, metrics


def main():
    sys.exit(
        "Retired. This builder manufactures the search path from the gold "
        "patch. v10 trains on real harness traces only: "
        "python scripts/traces_to_v10.py"
    )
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
    if args.split == "train" and not args.ids and not args.limit:
        for name in os.listdir(OUT):
            if name.endswith(".json"):
                os.remove(os.path.join(OUT, name))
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
                if msgs is None:
                    print(f"SKIP {t['instance_id']}: {metrics.get('error')}",
                          file=sys.stderr)
                    stats[t["instance_id"]] = metrics
                    continue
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
                   "source": "oracle_v9",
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
            "recovery": sum(1 for v in ok.values() if v.get("recovery")),
            "real_pytest": sum(1 for v in ok.values()
                               if v.get("pytest") == "real_pass"),
        }, f, indent=1)
    print(f"\nwrote {len(ok)} trajectories -> {OUT} "
          f"(errors: {len(stats) - len(ok)})")


if __name__ == "__main__":
    main()
