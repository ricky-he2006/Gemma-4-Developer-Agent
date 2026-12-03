"""Patch-contract schema: required before any solver edit.

Gold-blind. Used only to force a concrete RCA→edit commitment.

Localization gate (measured failure mode: gold file almost never hit):
  - target MUST include a concrete repo-relative .py path
  - that path MUST already have been read_file'd before set_patch_contract
"""

from __future__ import annotations

import json
import re
from typing import Any

REQUIRED_KEYS = (
    "root_cause",
    "evidence",
    "patch_intent",
    "invariants",
    "target",
    "test_plan",
)

_PATH_RE = re.compile(r"(?:^|[\s`\"'(=\:,])([\w./\-]+\.py)\b")


def _norm_path(p: str) -> str:
    s = (p or "").replace("\\", "/").strip()
    while s.startswith("./"):
        s = s[2:]
    if s.startswith("/workspace/"):
        s = s[len("/workspace/"):]
    return s.lstrip("/")


def extract_target_paths(target: str) -> list[str]:
    """Pull concrete .py paths out of a free-form target string."""
    t = target or ""
    found: list[str] = []
    seen: set[str] = set()
    for m in _PATH_RE.finditer(" " + t):
        p = _norm_path(m.group(1))
        if p and p not in seen:
            seen.add(p)
            found.append(p)
    # Also accept bare path-only targets.
    bare = _norm_path(t.split("::")[0].split(":")[0].split(" ")[0])
    if bare.endswith(".py") and bare not in seen:
        found.insert(0, bare)
    return found


def path_was_inspected(path: str, files_read: list[str]) -> bool:
    """True if path matches any inspected file (suffix / containment tolerant)."""
    pn = _norm_path(path)
    if not pn:
        return False
    for raw in files_read or []:
        rn = _norm_path(str(raw))
        if not rn:
            continue
        if pn == rn or pn.endswith(rn) or rn.endswith(pn):
            return True
        # basename match only if unique-looking (.py and len>3)
        if pn.split("/")[-1] == rn.split("/")[-1] and pn.endswith(".py"):
            return True
    return False


def localization_gate(
    target: str,
    files_read: list[str] | None,
) -> tuple[list[str], str]:
    """Return (target_paths, error). error empty iff gate passes."""
    paths = extract_target_paths(target)
    if not paths:
        return [], (
            "LOCALIZATION GATE: target must include a concrete repo-relative "
            ".py path (e.g. 'pkg/module.py::Class.method'), not just a symbol name"
        )
    read = list(files_read or [])
    if not read:
        return paths, (
            "LOCALIZATION GATE: no files read yet. read_file the intended "
            f"target ({paths[0]}) and cite observed code in evidence before "
            "set_patch_contract"
        )
    ok = [p for p in paths if path_was_inspected(p, read)]
    if not ok:
        inspected = sorted({_norm_path(f) for f in read if f})[:24]
        return paths, (
            "LOCALIZATION GATE: target path(s) "
            f"{paths} were never read_file'd. Read the target file first, "
            f"then set_patch_contract. inspected={inspected}"
        )
    return ok, ""


def validate_patch_contract(
    raw: Any,
    *,
    files_read: list[str] | None = None,
) -> tuple[dict[str, Any] | None, str]:
    """Return (normalized_contract, error). error empty iff valid."""
    data = raw
    if isinstance(raw, str):
        try:
            data = json.loads(raw)
        except Exception:
            return None, "patch_contract must be a JSON object"
    if not isinstance(data, dict):
        return None, "patch_contract must be a JSON object"

    missing = [k for k in REQUIRED_KEYS if not data.get(k)]
    if missing:
        return None, f"missing required keys: {missing}"

    evidence = data.get("evidence")
    if isinstance(evidence, str):
        evidence = [evidence]
    if not isinstance(evidence, list) or len([e for e in evidence if str(e).strip()]) < 2:
        return None, "evidence must be a list with at least 2 concrete items"

    target = data.get("target")
    if isinstance(target, list):
        target = ", ".join(str(t) for t in target)
    target = str(target or "").strip()
    if not target or len(target) < 3:
        return None, "target must name a specific file/symbol"

    # Hard localization gate — measured bottleneck from oracle postmortems.
    matched_paths, loc_err = localization_gate(target, files_read)
    if loc_err:
        return None, loc_err

    invariants = data.get("invariants")
    if isinstance(invariants, list):
        invariants = "; ".join(str(x) for x in invariants)
    test_plan = data.get("test_plan")
    if isinstance(test_plan, list):
        test_plan = "; ".join(str(x) for x in test_plan)

    contract = {
        "root_cause": str(data["root_cause"]).strip()[:2000],
        "evidence": [str(e).strip()[:800] for e in evidence if str(e).strip()][:8],
        "patch_intent": str(data["patch_intent"]).strip()[:1500],
        "invariants": str(invariants).strip()[:1500],
        "target": target[:500],
        "target_paths": matched_paths[:6],
        "test_plan": str(test_plan).strip()[:1500],
    }
    if len(contract["root_cause"]) < 20:
        return None, "root_cause too vague (need >=20 chars of concrete behavior)"
    if len(contract["patch_intent"]) < 15:
        return None, "patch_intent too vague"
    # Evidence should mention at least one target path basename.
    ev_blob = " ".join(contract["evidence"]).lower()
    if not any(p.split("/")[-1].lower() in ev_blob for p in matched_paths):
        return None, (
            "LOCALIZATION GATE: evidence must cite the target file basename "
            f"({matched_paths[0].split('/')[-1]}) with observed code/behavior"
        )
    return contract, ""


def format_contract(contract: dict[str, Any] | None) -> str:
    if not contract:
        return "(no patch contract yet — call set_patch_contract before edit_file)"
    lines = [
        "PATCH CONTRACT (binding):",
        f"ROOT CAUSE: {contract.get('root_cause')}",
        "EVIDENCE:",
    ]
    for i, e in enumerate(contract.get("evidence") or [], 1):
        lines.append(f"  {i}. {e}")
    lines.extend([
        f"PATCH INTENT: {contract.get('patch_intent')}",
        f"INVARIANTS: {contract.get('invariants')}",
        f"TARGET: {contract.get('target')}",
        f"TEST PLAN: {contract.get('test_plan')}",
    ])
    return "\n".join(lines)
