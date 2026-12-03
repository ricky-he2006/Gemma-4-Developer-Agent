---
name: locate
description: >
  Deterministic bug locator for the repo at /workspace. Run
  scripts/locate.py via run_skill_script with 2-4 real symbol queries;
  returns JSON with ranked candidate files, symbols with line ranges, and
  matching test files.
---

# locate

Runs `scripts/locate.py` inside the sandbox (cwd `/workspace`).

Invocation (exactly this shape):

    run_skill_script(
      skill_name="locate",
      file_path="scripts/locate.py",
      args=["Panel", "fit", "--limit", "5", "--root", "/workspace"],
    )

- queries: 2-4 REAL symbol names or short identifiers from the issue
  (identifiers, not prose), e.g. `"Panel"` `"fit"`
- `--limit 5` is the default you want; `--root /workspace` is required

Output (one JSON object):

    {"queries": [...],
     "candidates": [{"file": ..., "symbols": ["Name (a-b)"], "score": ...}],
     "test_files": [...], "hits": [...]}

`candidates[].file` values are real repo-relative paths — use them
verbatim as localization targets. `test_files` lists the strongest test
files to run against the fix.
