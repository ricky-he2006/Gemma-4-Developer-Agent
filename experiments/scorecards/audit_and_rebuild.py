#!/usr/bin/env python3
"""CPU audit: rebuild all scorecards + complementarity matrix. No GPU touch."""
from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import scorecard_lib as S


def main() -> None:
    payloads: dict[str, dict] = {}
    for key in S.CORPORA:
        print(f"BUILD {key}", flush=True)
        p = S.build_candidate(key)
        if p:
            payloads[key] = p
            c = p["combined"]
            print(
                f"  /48={c.get('resolved')}/{c.get('n')} mean_s={c.get('mean_sec_task')} "
                f"proj={c.get('proj_120_hours')} {c.get('proj_flag')}",
                flush=True,
            )
    matrix = S.complementarity_matrix(payloads)
    (S.SCORECARDS / "COMPLEMENTARITY.md").write_text(matrix)
    (S.SCORECARDS / "COMPLEMENTARITY.json").write_text(
        json.dumps(
            {
                k: {
                    "val32": p["combined"].get("resolved_ids_val32"),
                    "ext16": p["combined"].get("resolved_ids_ext16"),
                    "combined_n": p["combined"].get("resolved"),
                    "proj_flag": p["combined"].get("proj_flag"),
                    "proj_120_hours": p["combined"].get("proj_120_hours"),
                }
                for k, p in payloads.items()
            },
            indent=2,
        )
        + "\n"
    )
    S.update_index(payloads)
    audit = {
        "candidates": {
            k: {
                "val32": {x: p["val32"].get(x) for x in p["val32"] if x != "rows"},
                "ext16": {x: p["ext16"].get(x) for x in p["ext16"] if x != "rows"},
                "combined": p["combined"],
                "meta": p["meta"],
            }
            for k, p in payloads.items()
        },
        "schema_fields": [
            "Resolved",
            "Right File %",
            "Non-Empty %",
            "FileEditError count",
            "Timeout/Exit!=0 count",
            "Avg Tools",
            "Mean Sec/Task",
            "Projected 120-Task Serial Hours",
            "proj_flag SAFE|BORDERLINE|CUTOFF_RISK",
        ],
    }
    (S.SCORECARDS / "AUDIT.json").write_text(json.dumps(audit, indent=2) + "\n")
    print("WROTE", S.SCORECARDS / "COMPLEMENTARITY.md", flush=True)
    print("WROTE", S.SCORECARDS / "AUDIT.json", flush=True)


if __name__ == "__main__":
    main()
