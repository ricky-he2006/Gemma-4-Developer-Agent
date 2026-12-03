---
name: repolens
description: >
  Deterministic repo localizer. Run scripts/locate.py via run_skill_script
  with 2-4 real symbol queries; prints edit_file-safe code windows with
  line numbers only in FILE headers (<=90 lines). Call at most once before editing.
---

# repolens

Runs `scripts/locate.py` inside the sandbox (cwd `/workspace`).

Invocation (exact outer tool keys):

    run_skill_script(
      skill_name="repolens",
      file_path="scripts/locate.py",
      args=["Symbol", "keyword", "--limit", "5", "--root", "/workspace"],
    )

Copy code under each `# FILE: <path> (lines a-b)` header into `edit_file` as
`old_string` verbatim - no line-number prefixes are present in the code body.
