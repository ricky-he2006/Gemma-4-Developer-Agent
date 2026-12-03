---
name: locate
description: >
  Deterministic bug locator for the repo at /workspace. After load_skill,
  run scripts/locate.py via run_skill_script with 2-4 real symbol queries;
  returns ranked candidate files (never empty, every path verified on
  disk) and matching test files.
---

# locate

You loaded this skill. Your NEXT tool call must be the tool
`run_skill_script` with EXACTLY this JSON (fill the two query slots with
real identifiers from the issue — symbol / class / function names, not
prose):

    {"skill_name": "locate",
     "file_path": "scripts/locate.py",
     "args": ["<Sym>", "<keyword>", "--limit", "5", "--root", "/workspace"]}

If the issue gives no usable identifiers, call it ONCE with:

    {"skill_name": "locate",
     "file_path": "scripts/locate.py",
     "args": ["--limit", "5", "--root", "/workspace"]}

Rules:
- `skill_name` is ALWAYS "locate". `file_path` is ALWAYS "scripts/locate.py".
  Only `args` changes.
- Call `run_skill_script` ONCE for locate. Do NOT call a tool named
  `locate` (no such tool exists).
- `--limit 5` and `--root /workspace` are required in `args`.

Output (one JSON object):
- `candidates`: ranked list, every `.file` verified to exist on disk,
  NEVER empty. Use `candidates[0].file` verbatim.
- `candidates[].symbols`: like `"Name (a-b)"` = lines a-b of that file.
- `test_files`: strongest test files; pass `test_files[0]` to verify.
