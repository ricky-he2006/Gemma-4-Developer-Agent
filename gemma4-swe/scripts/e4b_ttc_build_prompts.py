#!/usr/bin/env python3
"""Generate e4b_ttc_v1 prompts that embed the canonical skill scripts verbatim.

The root system prompt teaches the orchestrator to materialize /tmp/verify.py
and the localizer prompt teaches it to materialize /tmp/locate.py. The script
bodies are spliced in from skills/*/  so prompt and script can never drift.
"""
from __future__ import annotations

from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SUB = ROOT / "submissions" / "e4b_ttc_v1"


def render(template_path: Path, body_path: Path, placeholder: str) -> str:
    tpl = template_path.read_text(encoding="utf-8")
    body = body_path.read_text(encoding="utf-8").rstrip("\n")
    assert placeholder in tpl, f"{template_path.name}: missing {placeholder}"
    # The heredoc delimiter must not appear in the script body.
    delim = placeholder.strip("_")
    assert delim not in body, f"heredoc delimiter {delim} found in {body_path.name}"
    return tpl.replace(placeholder, body) + "\n"


def main() -> None:
    (SUB / "prompts" / "system.md").write_text(
        render(SUB / "prompts" / "_template_system.md",
               SUB / "skills" / "verify" / "verify.py", "__VERIFY_BODY__"),
        encoding="utf-8")
    (SUB / "prompts" / "localizer.md").write_text(
        render(SUB / "prompts" / "_template_localizer.md",
               SUB / "skills" / "locate" / "locate.py", "__LOCATE_BODY__"),
        encoding="utf-8")
    print("generated:",
          (SUB / "prompts" / "system.md").stat().st_size,
          (SUB / "prompts" / "localizer.md").stat().st_size)


if __name__ == "__main__":
    main()
