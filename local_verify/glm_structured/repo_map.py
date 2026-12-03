"""Deterministic repository map — no LLM, no gold information."""

from __future__ import annotations

import ast
import os
import re
import tarfile
import tempfile
from collections import defaultdict
from pathlib import Path
from typing import Any

SKIP_DIRS = {
    ".git", ".hg", ".svn", ".tox", ".venv", "venv", "node_modules",
    "__pycache__", ".mypy_cache", ".pytest_cache", ".eggs", "dist",
    "build", ".ruff_cache", "htmlcov", ".idea", ".vscode",
}
SKIP_SUFFIXES = {".pyc", ".pyo", ".so", ".dll", ".o", ".a", ".whl", ".egg"}
SOURCE_HINTS = ("src", "lib", "pkg")
TEST_HINTS = ("test", "tests", "testing", "spec")
# Tutorials/docs/examples: keep discoverable but never outrank package source.
DOC_HINTS = ("docs_src", "docs", "doc", "examples", "example", "tutorial", "tutorials")
MAX_FILES = 180
MAX_SYMBOLS_PER_FILE = 12
MAX_KEYWORD_HITS = 40


def path_evidence_class(rel: str) -> str:
    """Classify a repo-relative path for locator priority / RCA gating."""
    rel_n = (rel or "").replace("\\", "/").lstrip("./")
    low = rel_n.lower()
    parts = low.split("/")
    name = Path(rel_n).name.lower()
    if any(p in DOC_HINTS or p.startswith("docs") for p in parts):
        return "doc_example"
    if (
        any(p in TEST_HINTS for p in parts)
        or name.startswith("test_")
        or name.endswith("_test.py")
        or "/tests/" in f"/{low}/"
    ):
        return "test"
    if parts and parts[0] in {"scripts", "tools", "benchmarks", "benchmark"}:
        return "other"
    if "/" not in low:
        return "other"
    # Callers often live next to package code; treat non-test package modules
    # as implementation by default (caller vs impl refined by the locator LLM).
    return "implementation"


def _priority_weight(rel: str) -> float:
    """Higher = preferred in keyword ranking / map presentation."""
    cls = path_evidence_class(rel)
    if cls == "implementation":
        return 4.0
    if cls == "test":
        return 2.0
    if cls == "doc_example":
        return 0.25
    return 1.0
KEYWORD_STOP = {
    "the", "and", "for", "with", "that", "this", "from", "into", "when",
    "have", "been", "will", "would", "could", "should", "about", "after",
    "before", "where", "which", "while", "there", "their", "then", "than",
    "also", "just", "like", "only", "some", "such", "very", "what", "your",
    "code", "file", "files", "test", "tests", "error", "issue", "bug",
    "fix", "patch", "python", "using", "used", "use", "does", "did",
    "not", "but", "can", "may", "are", "was", "were", "has", "had",
}


def _is_skipped(path: Path) -> bool:
    return any(part in SKIP_DIRS for part in path.parts)


def extract_keywords(problem_statement: str, limit: int = 24) -> list[str]:
    """Cheap keyword extraction from the issue text only."""
    text = problem_statement or ""
    # Prefer explicit identifiers / dotted names.
    idents = re.findall(r"\b[A-Za-z_][A-Za-z0-9_]{2,}\b", text)
    scored: dict[str, int] = defaultdict(int)
    for tok in idents:
        low = tok.lower()
        if low in KEYWORD_STOP or tok.isnumeric():
            continue
        # Keep CamelCase / snake_case / ALLCAPS more strongly.
        weight = 1
        if "_" in tok or (tok[0].isupper() and any(c.islower() for c in tok)):
            weight = 3
        elif tok.isupper() and len(tok) > 2:
            weight = 2
        scored[tok] += weight
    # Also catch backtick/`quoted` tokens.
    for m in re.findall(r"[`'\"]([A-Za-z_][A-Za-z0-9_.]{2,})[`'\"]", text):
        scored[m.split(".")[-1] if "." in m else m] += 4
    ranked = sorted(scored.items(), key=lambda kv: (-kv[1], kv[0].lower()))
    out: list[str] = []
    seen = set()
    for tok, _ in ranked:
        key = tok.lower()
        if key in seen:
            continue
        seen.add(key)
        out.append(tok)
        if len(out) >= limit:
            break
    return out


def _extract_symbols(py_path: Path) -> list[str]:
    try:
        src = py_path.read_text(encoding="utf-8", errors="replace")
        tree = ast.parse(src, filename=str(py_path))
    except Exception:
        return []
    syms: list[str] = []
    for node in tree.body:
        if isinstance(node, ast.ClassDef):
            syms.append(f"class {node.name}")
            for child in node.body:
                if isinstance(child, (ast.FunctionDef, ast.AsyncFunctionDef)):
                    if not child.name.startswith("_"):
                        syms.append(f"  def {child.name}")
                if len(syms) >= MAX_SYMBOLS_PER_FILE:
                    break
        elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            if not node.name.startswith("_"):
                syms.append(f"def {node.name}")
        if len(syms) >= MAX_SYMBOLS_PER_FILE:
            break
    return syms


def _classify_dirs(root: Path) -> dict[str, list[str]]:
    top = sorted(
        p.name for p in root.iterdir()
        if p.is_dir() and p.name not in SKIP_DIRS and not p.name.startswith(".")
    )
    source, tests, docs = [], [], []
    for name in top:
        low = name.lower()
        if any(h == low or h in low for h in DOC_HINTS) or low.startswith("docs"):
            docs.append(name)
        elif any(h in low for h in TEST_HINTS):
            tests.append(name)
        elif any(h == low or low.endswith(h) for h in SOURCE_HINTS):
            source.append(name)
    # Package dirs that look like the repo name (never promote docs into source).
    for name in top:
        if name not in source and name not in tests and name not in docs:
            if (root / name / "__init__.py").exists():
                source.append(name)
    return {
        "top_level": top,
        "source_dirs": source,
        "test_dirs": tests,
        "docs_dirs": docs,
    }


def _iter_py_files(root: Path) -> list[Path]:
    """Enumerate Python files before ranking them.

    Do not cap during ``os.walk``: alphabetical traversal visits ``docs`` and
    ``docs_src`` before package directories in many repositories, so an early
    cap silently omitted the implementation files that the ranking stage was
    meant to prioritize. The final prompt/map cap is applied after source and
    test roots have been ordered in ``build_repo_map_from_root``.
    """
    files: list[Path] = []
    for dirpath, dirnames, filenames in os.walk(root):
        path = Path(dirpath)
        dirnames[:] = [
            d for d in sorted(dirnames)
            if d not in SKIP_DIRS and not d.startswith(".")
        ]
        if _is_skipped(path.relative_to(root)):
            continue
        for fn in sorted(filenames):
            if not fn.endswith(".py"):
                continue
            if Path(fn).suffix in SKIP_SUFFIXES:
                continue
            files.append(path / fn)
    return files


def _keyword_file_hits(
    root: Path,
    files: list[Path],
    keywords: list[str],
    *,
    source_roots: list[str],
    test_roots: list[str],
    docs_roots: list[str],
) -> list[str]:
    if not keywords:
        return []
    pats = [re.compile(rf"\b{re.escape(k)}\b", re.I) for k in keywords[:16]]
    hits: list[tuple[float, int, str, str]] = []
    for fp in files:
        try:
            text = fp.read_text(encoding="utf-8", errors="replace")
        except Exception:
            continue
        raw = sum(1 for p in pats if p.search(text))
        if raw:
            rel = str(fp.relative_to(root)).replace("\\", "/")
            parts = rel.split("/")
            if any(p in DOC_HINTS or p.startswith("docs") for p in parts):
                cls = "doc_example"
            elif (
                any(p in TEST_HINTS for p in parts)
                or Path(rel).name.startswith("test_")
                or Path(rel).name.endswith("_test.py")
            ):
                cls = "test"
            elif parts and parts[0] in source_roots:
                cls = "implementation"
            elif parts and parts[0] in test_roots:
                cls = "test"
            elif parts and parts[0] in docs_roots:
                cls = "doc_example"
            else:
                cls = "other"
            weighted = raw * _priority_weight(rel)
            hits.append((weighted, raw, rel, cls))
    # Prefer package/test over docs even when docs have equal keyword hits.
    hits.sort(key=lambda x: (-x[0], -x[1], x[2]))
    return [
        f"{rel} (kw_hits={raw}, class={cls}, score={weighted:.2f})"
        for weighted, raw, rel, cls in hits[:MAX_KEYWORD_HITS]
    ]


def build_repo_map_from_root(root: Path, problem_statement: str = "") -> dict[str, Any]:
    """Build a compact map from an extracted repository root."""
    root = root.resolve()
    keywords = extract_keywords(problem_statement)
    dirs = _classify_dirs(root)
    py_files = _iter_py_files(root)

    # Prefer package source → tests → (later) docs; cap total files shown.
    prioritized: list[Path] = []
    preferred_roots = dirs["source_dirs"] + dirs["test_dirs"] + dirs.get("docs_dirs", [])
    for prefer in preferred_roots:
        preferred = root / prefer
        prioritized.extend([p for p in py_files if preferred in p.parents or p.parent == preferred])
    # Top-level py modules.
    prioritized.extend([p for p in py_files if p.parent == root])
    # Fill remaining, but keep docs from dominating the listed window.
    seen = set()
    ordered: list[Path] = []
    docs_listed = 0
    max_docs_listed = max(8, MAX_FILES // 10)
    for p in prioritized + py_files:
        if p in seen:
            continue
        rel = str(p.relative_to(root)).replace("\\", "/")
        if path_evidence_class(rel) == "doc_example":
            if docs_listed >= max_docs_listed:
                continue
            docs_listed += 1
        seen.add(p)
        ordered.append(p)
        if len(ordered) >= MAX_FILES:
            break

    file_entries: list[dict[str, Any]] = []
    for fp in ordered:
        rel = str(fp.relative_to(root)).replace("\\", "/")
        entry: dict[str, Any] = {"path": rel}
        # Cheap symbol extract only for non-test, modest-size files.
        try:
            size = fp.stat().st_size
        except OSError:
            size = 0
        is_test = any(h in rel.lower() for h in TEST_HINTS) or rel.startswith("test")
        if (not is_test) and size and size < 120_000:
            syms = _extract_symbols(fp)
            if syms:
                entry["symbols"] = syms
        file_entries.append(entry)

    likely_tests = [
        e["path"] for e in file_entries
        if any(h in e["path"].lower() for h in TEST_HINTS)
        or Path(e["path"]).name.startswith("test_")
        or Path(e["path"]).name.endswith("_test.py")
    ][:60]

    kw_hits = _keyword_file_hits(
        root, ordered, keywords,
        source_roots=dirs["source_dirs"],
        test_roots=dirs["test_dirs"],
        docs_roots=dirs.get("docs_dirs", []),
    )

    tree_lines: list[str] = []
    by_dir: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for e in file_entries:
        parent = str(Path(e["path"]).parent).replace("\\", "/")
        by_dir[parent].append(e)
    for parent in sorted(by_dir.keys())[:80]:
        tree_lines.append(f"{parent}/" if parent != "." else "./")
        for e in by_dir[parent][:30]:
            name = Path(e["path"]).name
            tree_lines.append(f"  {name}")
            for s in e.get("symbols") or []:
                tree_lines.append(f"    {s}")

    # Split keyword hits for prompts / metrics (docs never lead the list).
    kw_impl = [h for h in kw_hits if "class=implementation" in h]
    kw_test = [h for h in kw_hits if "class=test" in h]
    kw_docs = [h for h in kw_hits if "class=doc_example" in h]

    return {
        "top_level_directories": dirs["top_level"],
        "important_source_directories": dirs["source_dirs"],
        "test_directories": dirs["test_dirs"],
        "docs_directories": dirs.get("docs_dirs") or [],
        "likely_test_files": likely_tests,
        "issue_keywords": keywords,
        "keyword_file_matches": kw_hits,
        "keyword_file_matches_by_class": {
            "implementation": kw_impl[:25],
            "test": kw_test[:15],
            "doc_example": kw_docs[:8],
        },
        "file_count_listed": len(file_entries),
        "tree_text": "\n".join(tree_lines[:400]),
        "files": file_entries,
        "gold_free": True,
        "generator": "deterministic_repo_map_v2_docs_demoted",
        "locator_priority": [
            "package/library source",
            "directly related tests",
            "package callers / definitions",
            "graph/semantic neighbors",
            "docs_src / examples (LOW)",
            "docs prose (VERY LOW)",
        ],
    }


def build_repo_map_from_snapshot(
    snapshot: Path,
    problem_statement: str = "",
    work_dir: Path | None = None,
) -> dict[str, Any]:
    """Extract a snapshot tarball into a temp dir and map it (host-side)."""
    snapshot = Path(snapshot)
    if not snapshot.is_file():
        raise FileNotFoundError(f"snapshot not found: {snapshot}")

    def _run(td: Path) -> dict[str, Any]:
        with tarfile.open(snapshot, "r:*") as tf:
            tf.extractall(td, filter="data")
        # Find repo root (directory containing .git or top package).
        candidates = list(td.rglob(".git"))
        if candidates:
            root = candidates[0].parent
        else:
            kids = [p for p in td.iterdir() if p.is_dir()]
            root = kids[0] if len(kids) == 1 else td
        result = build_repo_map_from_root(root, problem_statement)
        result["snapshot"] = str(snapshot)
        result["repo_root_name"] = root.name
        return result

    if work_dir is not None:
        work_dir = Path(work_dir)
        work_dir.mkdir(parents=True, exist_ok=True)
        return _run(work_dir)
    with tempfile.TemporaryDirectory(prefix="glm_repo_map_") as td:
        return _run(Path(td))


def format_repo_map_for_prompt(repo_map: dict[str, Any], max_chars: int = 12000) -> str:
    """Compact text block suitable for injection into a teacher prompt."""
    by = repo_map.get("keyword_file_matches_by_class") or {}
    lines = [
        "Repository map (deterministic, gold-free):",
        f"Top-level: {', '.join(repo_map.get('top_level_directories') or [])}",
        f"Source dirs (PRIORITY): {', '.join(repo_map.get('important_source_directories') or [])}",
        f"Test dirs: {', '.join(repo_map.get('test_directories') or [])}",
        f"Docs/example dirs (LOW PRIORITY): {', '.join(repo_map.get('docs_directories') or [])}",
        "",
        "Locator priority (highest → lowest):",
    ]
    for p in repo_map.get("locator_priority") or []:
        lines.append(f"  - {p}")
    lines += [
        "",
        "Issue keywords:",
        ", ".join(repo_map.get("issue_keywords") or []) or "(none)",
        "",
        "Keyword matches — IMPLEMENTATION (search these first):",
    ]
    for hit in (by.get("implementation") or [])[:18]:
        lines.append(f"  - {hit}")
    if not (by.get("implementation") or []):
        lines.append("  - (no implementation keyword match in the mapped package files)")
    lines.append("")
    lines.append("Keyword matches — TESTS:")
    for hit in (by.get("test") or [])[:10]:
        lines.append(f"  - {hit}")
    lines.append("")
    lines.append("Keyword matches — DOCS/EXAMPLES (do NOT treat as root-cause proof):")
    for hit in (by.get("doc_example") or [])[:6]:
        lines.append(f"  - {hit}")
    lines.append("")
    lines.append("Likely test files:")
    for t in (repo_map.get("likely_test_files") or [])[:20]:
        lines.append(f"  - {t}")
    lines.append("")
    lines.append("Tree excerpt:")
    lines.append(repo_map.get("tree_text") or "")
    text = "\n".join(lines)
    if len(text) > max_chars:
        text = text[: max_chars - 20] + "\n...[truncated]..."
    return text
