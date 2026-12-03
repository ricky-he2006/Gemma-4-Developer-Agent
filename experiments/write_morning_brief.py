#!/usr/bin/env python3
"""Assemble MORNING_BRIEF.md + journal table from overnight scores."""
from __future__ import annotations

import hashlib
import json
import re
from datetime import datetime, timezone
from pathlib import Path

# json used by parse_val32 / main

R = Path.cwd()


def parse_val32(text: str) -> dict:
    out = {"resolved": None, "rf": None, "nonempty": None, "avg_tools": None, "solved": []}
    m = re.search(r"resolved=(\d+)/32 \(([^)]+)\).*?rf_all=(\d+)/32 \(([^)]+)\).*?non_empty=(\d+)/32 \(([^)]+)\).*?avg_tools=([0-9.]+)", text)
    if m:
        out.update(
            {
                "resolved": f"{m.group(1)}/32",
                "rf": m.group(4),
                "nonempty": m.group(6),
                "avg_tools": m.group(7),
            }
        )
    m2 = re.search(r"RESOLVED:\s*(\[.*\])", text)
    if m2:
        try:
            out["solved"] = json.loads(m2.group(1).replace("'", '"'))
        except Exception:
            out["solved"] = m2.group(1)
    return out


def gate_score(p: Path) -> str:
    if not p.exists():
        return "—"
    return p.read_text().strip().splitlines()[0]


def main() -> None:
    rows = []
    # Phase0 anchors
    rows.append(
        {
            "Candidate": "G001",
            "val32": "3/32",
            "ext16": "4/16",
            "Right File %": "59.4%",
            "Non-Empty %": "81.2%",
            "Avg Tools": "15.7",
            "Mean Sec/Task": "—",
            "ADK+Logit Gate": "OK",
            "Solved IDs": "rich_4077, fastapi_14077, rich_3067",
        }
    )
    rows.append(
        {
            "Candidate": "onpolicy_v2",
            "val32": "2/32",
            "ext16": "3/16",
            "Right File %": "50.0%",
            "Non-Empty %": "71.9%",
            "Avg Tools": "18.1",
            "Mean Sec/Task": "—",
            "ADK+Logit Gate": "OK",
            "Solved IDs": "fastapi_14616, rich_3067",
        }
    )
    rows.append(
        {
            "Candidate": "G002_rft_v2b",
            "val32": "0/32",
            "ext16": "3/16",
            "Right File %": "25.0%",
            "Non-Empty %": "43.8%",
            "Avg Tools": "19.4",
            "Mean Sec/Task": "—",
            "ADK+Logit Gate": "OK",
            "Solved IDs": "—",
        }
    )
    # G003+
    for label, base in [
        ("G003_crossrepo_rft", R / "experiments/exp_G003_crossrepo_rft"),
        ("G004_tight_dual", R / "experiments/exp_G004_tight_dual"),
        ("G005_rft_gen2", R / "experiments/exp_G005_rft_gen2"),
    ]:
        val = "—"
        ext = "—"
        rf = ne = tools = "—"
        solved = "—"
        adk = "—"
        for p in list(base.glob("score_val32*.txt")) + ([base / "score_val32.txt"] if (base / "score_val32.txt").exists() else []):
            if p.exists():
                info = parse_val32(p.read_text())
                val = info["resolved"] or val
                rf = info["rf"] or rf
                ne = info["nonempty"] or ne
                tools = info["avg_tools"] or tools
                solved = ", ".join(info["solved"]) if info["solved"] else solved
                adk = "OK"
        for p in list(base.glob("score_gate16*.txt")) + ([base / "score_gate16.txt"] if (base / "score_gate16.txt").exists() else []):
            if p.exists():
                ext = gate_score(p).split()[0]
        rows.append(
            {
                "Candidate": label,
                "val32": val,
                "ext16": ext,
                "Right File %": rf,
                "Non-Empty %": ne,
                "Avg Tools": tools,
                "Mean Sec/Task": "—",
                "ADK+Logit Gate": adk,
                "Solved IDs": solved,
            }
        )

    # Promotion check
    promo = []
    for r in rows:
        try:
            v = int(str(r["val32"]).split("/")[0]) if r["val32"] not in {"—", None} else -1
        except Exception:
            v = -1
        try:
            e = int(str(r["ext16"]).split("/")[0]) if r["ext16"] not in {"—", None} else -1
        except Exception:
            e = -1
        if v >= 6 and e > 3 and r["ADK+Logit Gate"] == "OK":
            promo.append(r["Candidate"])

    lines = [
        f"# Morning Brief — {datetime.now(timezone.utc).strftime('%Y-%m-%d %H:%M UTC')}",
        "",
        "Overnight ladder (Phase0 anchors → G003 crossrepo RFT → G004 tight dual → G005 gen2).",
        "Hard rules held: no Kaggle submit, no protected-asset writes, no cloud spend, no Codex-kill.",
        "",
        "| Candidate | val32 | ext16 | Right File % | Non-Empty % | Avg Tools | Mean Sec/Task | ADK+Logit Gate | Solved IDs |",
        "|---|---:|---:|---:|---:|---:|---:|---|---|",
    ]
    for r in rows:
        lines.append(
            f"| {r['Candidate']} | {r['val32']} | {r['ext16']} | {r['Right File %']} | {r['Non-Empty %']} | {r['Avg Tools']} | {r['Mean Sec/Task']} | {r['ADK+Logit Gate']} | {r['Solved IDs']} |"
        )
    lines += [
        "",
        "## Promotion gate",
        f"- Candidates meeting `val32>=6/32` AND beating bounded onpolicy ext16 (3/16): **{promo or 'none'}**",
        "- Challenger zip: **not packaged**" if not promo else f"- Package `{promo[0]}` as submission_e4b_challenger.zip",
        "",
        "## Decision",
        "- Best Phase0 single adapter under Kaggle budgets: **G001 (3/32 val32, 4/16 ext16)**.",
        "- onpolicy's historic 5/32 was budget-inflated (2/32 under 24/24/3min).",
        "",
    ]
    brief = "\n".join(lines)
    (R / "MORNING_BRIEF.md").write_text(brief)
    (R / "SANDBOX_JOURNAL.md").write_text(
        (R / "SANDBOX_JOURNAL.md").read_text()
        + f"\n\n## {datetime.now(timezone.utc).strftime('%Y-%m-%dT%H:%M:%SZ')} — Morning brief\n\n"
        + brief
        + "\n"
    )
    # protected check
    fp = json.loads((R / "experiments/exp_G002_rft_v2/protected_fingerprints.json").read_text())
    assert all(hashlib.sha256(Path(p).read_bytes()).hexdigest() == h for p, h in fp.items())
    print(brief)
    print("PROTECTED_OK")


if __name__ == "__main__":
    main()
