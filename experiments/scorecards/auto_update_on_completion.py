#!/usr/bin/env python3
"""Poll for clean59 / arm4_2 summary.json and rewrite full-schema scorecards + MORNING_BRIEF.

CPU-only. Never kills GPU jobs. Never touches protected assets / Kaggle.
Safe to run alongside existing watch_clean59_then_arm4_2.sh.
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import scorecard_lib as S

STATE = S.SCORECARDS / ".auto_update_state.json"
TARGETS = {
    "clean59": S.R / "experiments/exp_clean59_kaggle08_local48/summary.json",
    "arm4_2": S.R / "experiments/exp_arm4_2_kaggle05_local48/summary.json",
}


def load_state() -> dict:
    if STATE.exists():
        return json.loads(STATE.read_text())
    return {"done": {}}


def save_state(st: dict) -> None:
    STATE.write_text(json.dumps(st, indent=2) + "\n")


def maybe_update(key: str, summary_path: Path, st: dict) -> bool:
    if not summary_path.is_file():
        return False
    mtime = summary_path.stat().st_mtime
    prev = (st.get("done") or {}).get(key)
    if prev is not None and float(prev) >= mtime:
        return False
    print(f"UPDATE {key} from {summary_path}", flush=True)
    payload = S.build_candidate(key)
    if not payload:
        return False
    # refresh expected kaggle once local exists
    c = payload["combined"]
    if key == "clean59":
        payload["meta"]["expected_kaggle"] = "0.08 (matches observed public)"
        payload["meta"]["status"] = "scored"
    if key == "arm4_2":
        payload["meta"]["expected_kaggle"] = "0.05 (matches observed public)"
        payload["meta"]["status"] = "scored"
    # rewrite with updated meta
    S.write_scorecard(
        S.SCORECARDS / payload["meta"]["card_file"],
        payload["meta"],
        payload["val32"],
        payload["ext16"],
    )
    S.append_morning_brief(
        f"scorecard auto-update `{payload['meta']['name']}`",
        S.brief_snippet(payload),
    )
    # refresh complementarity + index for all known
    payloads = {}
    for k in S.CORPORA:
        payloads[k] = S.build_candidate(k)
    (S.SCORECARDS / "COMPLEMENTARITY.md").write_text(S.complementarity_matrix(payloads))
    S.update_index(payloads)
    st.setdefault("done", {})[key] = mtime
    save_state(st)
    print(
        f"DONE {key} /48={c.get('resolved')}/{c.get('n')} "
        f"proj={c.get('proj_120_hours')}h {c.get('proj_flag')}",
        flush=True,
    )
    return True


def main() -> None:
    once = "--once" in sys.argv
    st = load_state()
    print("AUTO_UPDATE_START", flush=True)
    while True:
        for key, path in TARGETS.items():
            try:
                maybe_update(key, path, st)
            except Exception as exc:  # noqa: BLE001
                print(f"ERR {key}: {exc}", flush=True)
        if once:
            break
        # exit if both done and arm4_2 summary exists (pipeline finished)
        if all(TARGETS[k].is_file() for k in TARGETS) and all(
            k in (st.get("done") or {}) for k in TARGETS
        ):
            print("AUTO_UPDATE_BOTH_DONE", flush=True)
            break
        time.sleep(30)


if __name__ == "__main__":
    main()
