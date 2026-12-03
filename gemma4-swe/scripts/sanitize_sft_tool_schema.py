#!/usr/bin/env python3
"""Validate or safely normalize immutable SFT trajectory copies.

Only unambiguous schema repairs can be normalized: the established file alias
`path` -> `filepath`, and an otherwise-argumentless `submit_patch` call with a
single redundant `patch_size` hint (the competition function accepts no args).
Missing edit text, conflicting aliases, unknown fields, invalid types, and
malformed JSON fail closed. Original inputs are never edited.
"""
from __future__ import annotations

import argparse
import copy
import json
import shutil
import sys
from pathlib import Path

SCHEMA = {
    "run_command": ({"command": str}, {}),
    "read_file": ({"filepath": str}, {"start_line": int, "end_line": int}),
    "edit_file": ({"filepath": str, "old_string": str, "new_string": str}, {"allow_multiple": bool}),
    "write_file": ({"filepath": str, "content": str}, {}),
    "get_status": ({}, {}),
    "submit_patch": ({}, {}),
    "search_similar_code": ({"query": str}, {"k": int}),
    "get_code_neighbors": ({"node": str}, {"edge_type": str, "max_neighbors": int}),
    "get_code_subgraph": ({"nodes": list}, {}),
}
SKIP = {"stats.json", "manifest.json", "sanity.json"}


class Reject(Exception):
    pass


def parse_args_value(value):
    was_string = isinstance(value, str)
    if was_string:
        def no_duplicate_keys(pairs):
            result = {}
            for k, v in pairs:
                if k in result:
                    raise Reject(f"duplicate JSON argument key: {k}")
                result[k] = v
            return result
        try:
            value = json.loads(value, object_pairs_hook=no_duplicate_keys)
        except Exception as e:
            raise Reject(f"malformed arguments JSON: {e}") from e
    if not isinstance(value, dict):
        raise Reject("tool arguments must be an object")
    return value, was_string


def validate_tool_call(call: dict, *, normalize: bool) -> tuple[dict, list[str], bool]:
    if not isinstance(call, dict) or not isinstance(call.get("function"), dict):
        raise Reject("tool call lacks function object")
    function = call["function"]
    name = function.get("name")
    if name not in SCHEMA:
        raise Reject(f"unknown tool name: {name!r}")
    args, was_string = parse_args_value(function.get("arguments"))
    before = copy.deepcopy(args)
    required, optional = SCHEMA[name]
    allowed = set(required) | set(optional)

    # Safe normalization: a unique legacy path key on file tools.
    file_tool = name in {"read_file", "edit_file", "write_file"}
    if file_tool and "path" in args:
        if "filepath" in args:
            raise Reject("ambiguous path and filepath are both present")
        if not normalize:
            raise Reject("legacy path requires safe path->filepath normalization")
        args["filepath"] = args.pop("path")

    # Some old Gemma traces supplied patch_size even though submit_patch is a
    # zero-argument tool. The value is merely a claim about the pending diff;
    # the tool ignores it and returns its authoritative patch_size. Strip it
    # only when it is the sole argument and scalar. Never discard other fields.
    if name == "submit_patch" and args:
        size_hint = args.get("patch_size")
        valid_size_hint = ((type(size_hint) is int and size_hint > 0) or
                           (isinstance(size_hint, str) and size_hint.isdigit() and int(size_hint) > 0))
        if not normalize or set(args) != {"patch_size"} or not valid_size_hint:
            raise Reject("submit_patch accepts no arguments; extra fields are ambiguous")
        args = {}

    unknown = set(args) - allowed
    if unknown:
        raise Reject(f"unknown argument fields: {sorted(unknown)}")
    missing = set(required) - set(args)
    if missing:
        raise Reject(f"missing required arguments: {sorted(missing)}")
    for key, value in args.items():
        expected = required.get(key, optional.get(key))
        # bool is a subclass of int in Python, so test it explicitly.
        if expected is int and isinstance(value, bool):
            raise Reject(f"{key} must be integer, not boolean")
        if not isinstance(value, expected):
            raise Reject(f"{key} must be {expected.__name__}")
        if expected is str and not value and key in {"filepath", "command", "old_string", "query", "node"}:
            raise Reject(f"{key} must be non-empty")
        if key == "nodes" and not all(isinstance(x, str) and x for x in value):
            raise Reject("nodes must contain only non-empty strings")
    if name == "edit_file" and not args["old_string"]:
        raise Reject("edit_file old_string must be non-empty; never synthesize it")

    out = copy.deepcopy(call)
    out["function"]["arguments"] = json.dumps(args, ensure_ascii=False, separators=(",", ":")) if was_string else args
    return out, [], before != args


def walk_messages(record: dict):
    for mi, message in enumerate(record.get("messages") or []):
        if not isinstance(message, dict):
            continue
        for ci, call in enumerate(message.get("tool_calls") or []):
            yield mi, ci, call


def process_record(record: dict, *, normalize: bool) -> tuple[dict, list[dict], int]:
    out = copy.deepcopy(record)
    issues = []
    normalized = 0
    for mi, ci, call in walk_messages(record):
        try:
            safe_call, _, changed = validate_tool_call(call, normalize=normalize)
            out["messages"][mi]["tool_calls"][ci] = safe_call
            normalized += int(changed)
        except Reject as e:
            fn = ((call or {}).get("function") or {}) if isinstance(call, dict) else {}
            issues.append({"message_index": mi, "call_index": ci, "tool": fn.get("name"), "error": str(e)})
    return out, issues, normalized


def json_files(path: Path) -> list[Path]:
    if path.is_file():
        return [path]
    return sorted(p for p in path.rglob("*.json") if p.name not in SKIP)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("inputs", nargs="+", type=Path)
    ap.add_argument("--normalize-path-alias", action="store_true")
    ap.add_argument("--output", type=Path, help="new output directory; inputs are never modified")
    ap.add_argument("--report", type=Path)
    args = ap.parse_args()

    source_files = []
    for path in args.inputs:
        path = path.resolve()
        if not path.exists():
            ap.error(f"input does not exist: {path}")
        source_files.extend(json_files(path))
    source_files = list(dict.fromkeys(source_files))
    findings = []
    normalized_total = 0
    transformed = {}
    for path in source_files:
        try:
            record = json.loads(path.read_text(encoding="utf-8"))
        except Exception as e:
            findings.append({"file": str(path), "error": f"invalid trajectory JSON: {e}"})
            continue
        if not isinstance(record, dict) or not isinstance(record.get("messages"), list):
            continue
        out, issues, normalized = process_record(record, normalize=args.normalize_path_alias)
        normalized_total += normalized
        transformed[path] = out
        if issues:
            findings.append({"file": str(path), "task_id": record.get("task_id"), "issues": issues})

    report = {
        "tool_schema_source": "gemma-4-developer-agent/HARNESS_README.md",
        "inputs": [str(Path(p).resolve()) for p in args.inputs],
        "trajectory_files_with_messages": len(transformed),
        "malformed_trajectory_count": sum("issues" in f or "error" in f for f in findings),
        "malformed_tool_calls": sum(len(f.get("issues", [])) for f in findings),
        "safe_path_alias_normalizations": normalized_total,
        "normalization_enabled": args.normalize_path_alias,
        "training_ready": not findings,
        "findings": findings,
    }
    if args.report:
        report_path = args.report.resolve()
        report_path.parent.mkdir(parents=True, exist_ok=True)
        report_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    if args.output:
        output = args.output.resolve()
        if output.exists():
            raise SystemExit(f"refusing existing output path: {output}")
        if findings:
            raise SystemExit("refusing to write sanitized corpus: unresolved schema errors remain; see report")
        output.mkdir(parents=True)
        for source, record in transformed.items():
            try:
                rel = source.relative_to(args.inputs[0].resolve()) if len(args.inputs) == 1 and args.inputs[0].resolve().is_dir() else Path(source.name)
            except ValueError:
                rel = Path(source.name)
            target = output / rel
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_text(json.dumps(record, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))
    if findings:
        sys.exit(1)


if __name__ == "__main__":
    main()
