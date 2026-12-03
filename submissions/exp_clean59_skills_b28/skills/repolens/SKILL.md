---
name: repolens
description: >
  Deterministic repo localizer. Run scripts/locate.py via run_skill_script
  with 2-4 real symbol queries; returns ranked candidate files, line ranges
  (<=120 lines), and matching tests. Call at most once before editing.
---

# repolens

Runs `scripts/locate.py` inside the sandbox (cwd `/workspace`).

Invocation (exact outer tool keys):

    run_skill_script(
      skill_name="repolens",
      file_path="scripts/locate.py",
      args=["Symbol", "keyword", "--limit", "5", "--root", "/workspace"],
    )

Use returned file/line ranges as `read_file` targets with slices of at most 120 lines.
