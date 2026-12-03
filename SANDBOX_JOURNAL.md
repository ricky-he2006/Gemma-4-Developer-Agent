# SANDBOX JOURNAL — Nonstop E4B Research Loop

**Bar to beat:** `5/32 (15.6%)` on val32 (`arm4_3 + e4b_onpolicy_v2`).  
**Codex in flight:** `M001` (merge v2⊕g001), `M002` (Stage1=G001→Stage2=v2). GPU held — CPU work only until free.  
**Protected assets:** untouched (`PROTECTED_OK` hash check).

---

## 2026-11-28 ~22:22 EST — Boot + Forensics

### Baseline autopsy (read-only)
- Winner: `submissions/e4b_ttc_arm4_3_onpolicy_v2/` → **5/32** solved: `fastapi_14077`, `fastapi_14297`, `fastapi_14463`, `fastapi_14616`, `rich_3471`.
- Failure taxonomy (27 fails): A_WRONG_FILE 6, B_EMPTY_PATCH 5, C_EDIT_MECHANICS 5, E_PREMATURE_SUBMIT 5, D_LOGIC 3, F_COMPACTION 3.
- Empirical constraints: Stage1 `baseline_solver.md` edits degrade `onpolicy_v2`; skills unused by LoRA (F001 0/10); tiny clean SFT underpowered (F003 1/10).
- **G001 alone 4/32** but complementary solves: `rich_3882`, `rich_4077`, `fastapi_14297`, `fastapi_14077`. Union with baseline ≈ 7 distinct.
- `cosine(v2, G001) ≈ 0.9998` (rel L2 diff ≈ 0.02) → linear merges barely move weights; **dual-adapter topology / CAT** preferred over soft average.

### M001 live (partial, still running)
- Solves so far: `fastapi_14360`, `rich_4077`, `fastapi_14297` (3+ in progress). Lost baseline `fastapi_14463` and `fastapi_14077` on completed shards.

---

## SB_001 — Inverse dual (Stage1=v2, Stage2=G001 clean-tree)

- **Hypothesis:** Keep Stage1 byte-identical to winner so baseline-5 early-exit; Stage2=G001 on `git checkout -- .` clean tree captures G001-only wins without inheriting wrong-file damage. Inverse of M002.
- **Submission:** `submissions/exp_SB_001_v2_then_g001/` — `ADK_VALIDATION=OK` (2 adapters).
- **Status:** Scaffolded. Waiting on GPU (Codex M001/M002).
- **Next gate:** Tier1 `rich_4077` + smoke `fastapi_14077` → Tier2 10-slice → Tier3 val32.

## SB_002 / SB_002b — Soft linear merges

- `adapters/exp_SB_002_soft015` = `0.85·v2 + 0.15·G001` (cosine≈v2 0.999995) — `submissions/exp_SB_002_soft015/` VALID=OK.
- `adapters/exp_SB_002b_soft030` = `0.70·v2 + 0.30·G001` (cosine≈v2 0.999981) — `submissions/exp_SB_002b_soft030/` VALID=OK.
- **Learning:** Soft merges are nearly identical to v2; deprioritize vs SB_001/SB_003 unless M001 (stronger merge) beats 5/32.

## SB_003 — CAT concat LoRA r32

- `adapters/exp_SB_003_cat_r32` = concat A/B along rank, `r=32`, `lora_alpha=64` (~73MB). Submission VALID=OK.
- **Hypothesis:** Preserve both subspaces without averaging destruction. Needs vLLM restart with this adapter + `max-lora-rank≥32` (container already has 128).

## SB_005 — Escalation-only verify gate (Stage1 locked)

- `submissions/exp_SB_005_escalation_verify/` — Stage1 identical v2; Stage2 prompt mandates `py_compile`+non-empty diff via `run_command` before submit. VALID=OK.
- Addresses B_EMPTY / C_SYNTAX / E_PREMATURE on fail path only.

---

## Queue (GPU serialize)

1. Finish reading M001/M002 scores when Codex exits.
2. **SB_001** Tier1→2 first (reuses loaded `e4b_onpolicy_v2` + `exp_G001_e4b_sft82` on `vllm-e4b-m001-m002`).
3. SB_005 Tier2 (same container).
4. Restart vLLM for SB_003 CAT if dual underperforms.
5. SB_008 3-stage ladder if SB_001 shows complementary lift.

**Challenger zip:** none yet (no beat of 5/32).

## Forensic note — `rich_4077` localization fork
- **G001 win patch:** adds `FileProxy.isatty()` in `rich/file_proxy.py` (correct).
- **Baseline fail patch:** mutates `Console.is_terminal` in `rich/console.py` (wrong file / wrong abstraction).
- Confirms Stage2=G001 clean-tree (SB_001) is the right complementary recovery path for A_WRONG_FILE class.

## SB_006 — LoopAgent G001 (scaffolded)
- `submissions/exp_SB_006_loop_g001/` ADK_VALIDATION=OK — Stage1 v2 + LoopAgent(max_iterations=2) G001.
- Queued after SB_001/SB_005 if Stage2 one-shot is insufficient.

## SB_008 — 3-stage ladder (scaffolded)
- `submissions/exp_SB_008_ladder_v2_g001_v2/` ADK_VALIDATION=OK — v2@0.1 → G001@0.5 clean → v2@0.3 rescue.


- continuum: Continuum waiting for SB_001 runner to finish

## SB_001a / SB_009 ablations (scaffolded, queued)
- `exp_SB_001a_v2_g001_noclean`: Stage2=G001 **without** clean-tree (isolates adapter vs reset).
- `exp_SB_009_v2_cleantree`: Stage2=v2 **with** clean-tree only (isolates reset vs adapter).
- Together with SB_001 they form a 2×2 factorial once GPU opens.


## 2026-11-28 ~22:40 EST — Merge forensics + more scaffolds
- **M001 reverse-engineered as exact `0.5·v2 + 0.5·G001`** (residual ~0). Explains lost baseline wins (`fastapi_14463`, `fastapi_14077`) while gaining `fastapi_14360`/`rich_4077`.
- Baseline reconfirmed: **5/32**, rf_all=17/32, **12 right-file fails** (7 with FileEditError) — edit mechanics + incomplete multi-file patches dominate near-misses.
- New scaffolds VALID=OK: `SB_011` (esc temp 0.6), `SB_012` (0.9/0.1 soft), `SB_014` (top-5% magnitude graft G001→v2).
- G001 train overlap with val32/heldout: **0**.
- Waiters still polling; M001 ~26–32 tasks @ 3 wins; M002 not started yet.


## 2026-11-28 22:47 EST — M001 FINAL (bar unchanged)

```
exp_M001_merge_v2_g001: n=32 | resolved=3/32 (9.4%) | rf_all=17/32 (53.1%) | rf_fail=14/29 (48.3%) | non_empty=26/32 (81.2%) | avg_tools=29.8 | exit=2:5 | exit=124:2 | FileEditError:8 | timeout_300s:0
RESOLVED: ['fastapi_14360', 'rich_4077', 'fastapi_14297']
```

- **Verdict:** 50/50 linear merge **loses** vs baseline 5/32. Gains complementary tasks but destroys baseline edit precision.
- **Implication:** Deprioritize uniform soft merges (SB_002/012). Elevate **SB_001 inverse dual** and **SB_003 CAT**. Soft grafts (SB_014) still secondary.
- M002 (G001→v2) just started. Expect Stage1 distribution shift; if M002 <5/32, further validates SB_001 ordering.
- **SB_016** scaffolded: SB_001 + verify gate (`ADK_VALIDATION=OK`).
- Clean SFT pool for later: 21 FEE-free traces, 0 val/held overlap (`experiments/exp_SB_015_comp_loc_sft/pool_ids.json`).


## Scaffold inventory (ADK OK, awaiting GPU)
| ID | Idea | Path |
|---|---|---|
| SB_001 | Inverse dual v2→G001 clean-tree | `submissions/exp_SB_001_v2_then_g001/` |
| SB_001a | Dual G001 no clean-tree | `submissions/exp_SB_001a_v2_g001_noclean/` |
| SB_002/002b/012 | Soft linear merges | deprioritized after M001 3/32 |
| SB_003 | CAT r32 concat | `submissions/exp_SB_003_cat_r32/` |
| SB_004 | Parallel tool-less patchers + verifier | `submissions/exp_SB_004_parallel_probe/` VALID |
| SB_005 | Escalation verify gate | `submissions/exp_SB_005_escalation_verify/` |
| SB_006 | LoopAgent G001 | `submissions/exp_SB_006_loop_g001/` |
| SB_008 | 3-stage ladder | `submissions/exp_SB_008_ladder_v2_g001_v2/` |
| SB_009 | Clean-tree only (v2) | `submissions/exp_SB_009_v2_cleantree/` |
| SB_011 | Esc temp 0.6 | `submissions/exp_SB_011_esc_temp06/` |
| SB_014 | Top-5% G001 graft | `submissions/exp_SB_014_topk_graft/` |
| SB_016 | Dual + verify | `submissions/exp_SB_016_dual_verify/` |

**Eval order when GPU frees:** SB_001 → SB_005 → (if lift) SB_016/SB_008 → SB_004 → SB_003 (needs vLLM reload).


## 2026-11-28 23:14 EST — Live status
- **M001 FINAL:** 3/32 (9.4%) — below bar. Soft 50/50 merge rejected.
- **M002 in flight:** ~23/32 tasks done; wins so far `fastapi_14463`, `rich_4077` (2). Still running.
- **SB_001 waiter** + continuum still polling every 120s; 14 SB scaffolds ADK OK.
- Bar remains **5/32**.


## 2026-11-28 23:17 EST — Hard rules persisted
- Project rule: `.cursor/rules/spark-sandbox-hard-rules.mdc` (alwaysApply)
- Skills: `.cursor/skills/spark-sandbox-hard-rules/` + `~/.cursor/skills/spark-sandbox-hard-rules/`
- Agent store: `HARD_RULES_SANDBOX.md`
- Constraints locked: **no spend / no GPU buy / repo-only / no computer-use clicking**


- overnight: OVERNIGHT START

- overnight: Codex GPU busy — sleep 120s

## 2026-11-28 23:18 EST — Overnight autonomy armed
- User asleep; continuing without approvals under hard rules (no spend / repo-only / no computer-use).
- `experiments/overnight_loop.py` queued: wait GPU → SB_001 → SB_018 → SB_005 → SB_016 → SB_008 → SB_004 Tier2, promote ≥3/10 to val32, package challenger if >bar.
- Bar still 5/32 pending M002 final.


- overnight: OVERNIGHT START

- overnight: Codex GPU busy — sleep 120s

## 2026-11-28 23:20 EST — Hunting while you sleep
- Single orchestrator: `experiments/overnight_loop.py` (PID live).
- Queue: SB_001 → SB_018 → SB_005 → SB_016 → SB_008 → SB_004 → SB_019; then optional CAT phase2.
- M002 partial (~25 done): only `fastapi_14463`,`rich_4077` — lost `fastapi_14077`,`fastapi_14297`,`fastapi_14616`. Supports **inverse** dual (v2 first), not M002 order.
- Hard rules active. No spend. Repo-only. Codex untouched.


- overnight: OVERNIGHT START

- overnight: Codex GPU busy — sleep 120s

- overnight: Codex GPU busy — sleep 120s

- overnight: Codex GPU busy — sleep 120s

- overnight: Codex GPU busy — sleep 120s

- overnight: Codex GPU busy — sleep 120s

- overnight: Codex GPU busy — sleep 120s

## M002 FINAL
```
exp_M002_dual_g001_v2: n=32 | resolved=2/32 (6.2%) | rf_all=20/32 (62.5%) | rf_fail=18/30 (60.0%) | non_empty=27/32 (84.4%) | avg_tools=23.2 | exit=2:3 | exit=124:2 | FileEditError:13 | timeout_300s:0
  RESOLVED: ['fastapi_14463', 'rich_4077']

```

- overnight: Codex GPU busy — sleep 120s

## M002 FINAL
```
exp_M002_dual_g001_v2: n=32 | resolved=2/32 (6.2%) | rf_all=20/32 (62.5%) | rf_fail=18/30 (60.0%) | non_empty=27/32 (84.4%) | avg_tools=23.2 | exit=2:3 | exit=124:2 | FileEditError:13 | timeout_300s:0
  RESOLVED: ['fastapi_14463', 'rich_4077']

```

- overnight: OVERNIGHT START

- overnight: GPU free

- overnight: INGEST exp_M001_merge_v2_g001: exp_M001_merge_v2_g001: n=32 | resolved=3/32 (9.4%) | rf_all=17/32 (53.1%) | rf_fail=14/29 (48.3%) | non_empty=26/32 (81.2%) | avg_tools=29.8 | exit=2:5 | exit=124:2 | FileEditError:8 | timeout_300s:0
  RESOLVED: ['fastapi_14360', 'rich_4077', 'fastapi_14297']

- overnight: INGEST exp_M002_dual_g001_v2: exp_M002_dual_g001_v2: n=32 | resolved=2/32 (6.2%) | rf_all=20/32 (62.5%) | rf_fail=18/30 (60.0%) | non_empty=27/32 (84.4%) | avg_tools=23.2 | exit=2:3 | exit=124:2 | FileEditError:13 | timeout_300s:0
  RESOLVED: ['fastapi_14463', 'rich_4077']

- overnight: bar=5

- overnight: EVAL exp_SB_001_t2 sub=exp_SB_001_v2_then_g001

- overnight: exp_SB_001_t2: n=10 | resolved=1/10 (10.0%) | rf_all=8/10 (80.0%) | rf_fail=7/9 (77.8%) | non_empty=8/10 (80.0%) | avg_tools=26.9 | exit=2:0 | exit=124:0 | FileEditError:4 | timeout_300s:0
  RESOLVED: ['rich_4077']

- overnight: STOP exp_SB_001_v2_then_g001 at Tier2 1/10 < 3

- overnight: EVAL exp_SB_018_t2 sub=exp_SB_018_minimal_dual

- overnight: exp_SB_018_t2: n=10 | resolved=3/10 (30.0%) | rf_all=7/10 (70.0%) | rf_fail=4/7 (57.1%) | non_empty=7/10 (70.0%) | avg_tools=30.6 | exit=2:1 | exit=124:0 | FileEditError:6 | timeout_300s:0
  RESOLVED: ['fastapi_14463', 'fastapi_14077', 'rich_4077']

- overnight: PROMOTE exp_SB_018_minimal_dual Tier2=3/10 -> val32

- overnight: exp_SB_018_val32: n=32 | resolved=3/32 (9.4%) | rf_all=16/32 (50.0%) | rf_fail=13/29 (44.8%) | non_empty=23/32 (71.9%) | avg_tools=31.2 | exit=2:4 | exit=124:3 | FileEditError:10 | timeout_300s:0
  RESOLVED: ['rich_3882', 'rich_4077', 'fastapi_14077']

- overnight: EVAL exp_SB_005_t2 sub=exp_SB_005_escalation_verify

- overnight: exp_SB_005_t2: n=10 | resolved=2/10 (20.0%) | rf_all=7/10 (70.0%) | rf_fail=5/8 (62.5%) | non_empty=8/10 (80.0%) | avg_tools=21.6 | exit=2:1 | exit=124:0 | FileEditError:3 | timeout_300s:0
  RESOLVED: ['fastapi_14463', 'rich_3882']

- overnight: STOP exp_SB_005_escalation_verify at Tier2 2/10 < 3

- overnight: EVAL exp_SB_016_t2 sub=exp_SB_016_dual_verify

- overnight: exp_SB_016_t2: n=10 | resolved=1/10 (10.0%) | rf_all=6/10 (60.0%) | rf_fail=5/9 (55.6%) | non_empty=8/10 (80.0%) | avg_tools=27.7 | exit=2:0 | exit=124:0 | FileEditError:2 | timeout_300s:0
  RESOLVED: ['fastapi_14077']

- overnight: STOP exp_SB_016_dual_verify at Tier2 1/10 < 3

- overnight: EVAL exp_SB_008_t2 sub=exp_SB_008_ladder_v2_g001_v2

- overnight: exp_SB_008_t2: n=10 | resolved=3/10 (30.0%) | rf_all=9/10 (90.0%) | rf_fail=6/7 (85.7%) | non_empty=9/10 (90.0%) | avg_tools=24.0 | exit=2:0 | exit=124:0 | FileEditError:2 | timeout_300s:0
  RESOLVED: ['fastapi_14463', 'fastapi_14077', 'rich_4077']

- overnight: PROMOTE exp_SB_008_ladder_v2_g001_v2 Tier2=3/10 -> val32

- overnight: exp_SB_008_val32: n=32 | resolved=0/32 (0.0%) | rf_all=13/32 (40.6%) | rf_fail=13/32 (40.6%) | non_empty=18/32 (56.2%) | avg_tools=27.0 | exit=2:4 | exit=124:1 | FileEditError:12 | timeout_300s:0
  RESOLVED: []

- overnight: EVAL exp_SB_004_t2 sub=exp_SB_004_parallel_probe

- overnight: exp_SB_004_t2: n=10 | resolved=2/10 (20.0%) | rf_all=6/10 (60.0%) | rf_fail=4/8 (50.0%) | non_empty=7/10 (70.0%) | avg_tools=29.0 | exit=2:1 | exit=124:0 | FileEditError:5 | timeout_300s:0
  RESOLVED: ['fastapi_14463', 'fastapi_14077']

- overnight: STOP exp_SB_004_parallel_probe at Tier2 2/10 < 3

- overnight: EVAL exp_SB_019_t2 sub=exp_SB_019_v2_clean_then_g001

- overnight: exp_SB_019_t2: n=10 | resolved=2/10 (20.0%) | rf_all=8/10 (80.0%) | rf_fail=6/8 (75.0%) | non_empty=8/10 (80.0%) | avg_tools=27.1 | exit=2:0 | exit=124:0 | FileEditError:3 | timeout_300s:0
  RESOLVED: ['fastapi_14077', 'rich_4077']

- overnight: STOP exp_SB_019_v2_clean_then_g001 at Tier2 2/10 < 3

- overnight: Fallback val32 on best Tier2=3 exp_SB_018_minimal_dual

- overnight: exp_SB_best_val32: n=32 | resolved=2/32 (6.2%) | rf_all=14/32 (43.8%) | rf_fail=12/30 (40.0%) | non_empty=22/32 (68.8%) | avg_tools=34.1 | exit=2:2 | exit=124:1 | FileEditError:9 | timeout_300s:0
  RESOLVED: ['fastapi_14077', 'rich_3067']

- overnight: PHASE2_CAT attempting vLLM reload for CAT r32

- overnight: PHASE2_CAT waiting for startup

- overnight: exp_SB_003_t2: n=10 | resolved=1/10 (10.0%) | rf_all=6/10 (60.0%) | rf_fail=5/9 (55.6%) | non_empty=7/10 (70.0%) | avg_tools=43.0 | exit=2:0 | exit=124:0 | FileEditError:2 | timeout_300s:0
  RESOLVED: ['fastapi_14463']

- overnight: OVERNIGHT CYCLE DONE best_tier2=3 bar=5 best=exp_SB_018_minimal_dual

- cycle2: CYCLE2 START

## 2026-11-29 ~10:15 EST — User check-in + Cycle 2

### Overnight Cycle 1 verdict
| Candidate | Tier2 | val32 | Note |
|---|---:|---:|---|
| Baseline bar | 3/10 | **5/32** | still champion |
| M001 50/50 merge | — | 3/32 | fail |
| M002 G001→v2 | — | 2/32 | fail |
| SB_001 heavy dual | 1/10 | — | prompt rewrite hurt |
| **SB_018 minimal dual** | **3/10** | **3/32** | complementary solves, lost others |
| SB_008 ladder | 3/10 | **0/32** | Tier2 mirage |
| SB_005/016/004/019/003 | ≤2/10 | — | stop |
| Challenger zip | — | — | **none** |

### Cycle 2 started
- SB_020 baseline sanity on current vLLM
- SB_022 adapter-only Stage2=G001 (prompts unchanged)
- SB_014 topk graft; SB_001a noclean if sanity holds


- cycle2: exp_SB_020_t2: n=10 | resolved=1/10 (10.0%) | rf_all=4/10 (40.0%) | rf_fail=3/9 (33.3%) | non_empty=7/10 (70.0%) | avg_tools=34.4 | exit=2:2 | exit=124:0 | FileEditError:4 | timeout_300s:0
  RESOLVED: ['fastapi_14463']

- cycle2: sanity Tier2=1/10 (expect ~3)

- cycle2: exp_SB_022_t2: n=10 | resolved=1/10 (10.0%) | rf_all=6/10 (60.0%) | rf_fail=5/9 (55.6%) | non_empty=7/10 (70.0%) | avg_tools=16.0 | exit=2:1 | exit=124:0 | FileEditError:2 | timeout_300s:0
  RESOLVED: ['rich_3882']

- cycle2: exp_SB_014_t2: n=10 | resolved=0/10 (0.0%) | rf_all=0/10 (0.0%) | rf_fail=0/10 (0.0%) | non_empty=0/10 (0.0%) | avg_tools=0.0 | exit=2:0 | exit=124:0 | FileEditError:0 | timeout_300s:0
  RESOLVED: []

- cycle2: CYCLE2 DONE


## 2026-11-29T13:52:50 — Cursor takeover of G002_rft_v2
- Pass@8 workers left running (do not kill).
- STEP1 Super audit OK: 11 traces, 0 heldout/revocation overlap; G001-compat sanitized jsonl ready.
- `prepare_data.py` / `train_rft.py` hooked for Super 1× + 0/8 upsample.
- Waiting for 728/728 then blend→train→val32.


## 2026-11-30T02:18:12.143468+00:00 — G001_rft_v2 completed val32 and safety audit

Training lineage: 81 training examples / 57 unique tasks, 77 unique patch hashes (G001 retention + Pass@8 + Super teacher/upsampling per Cursor takeover). Pass@8: 728 attempts, 76 passing rollouts /18 tasks. Heldout overlap: 0.

```text
G001_rft_v2: n=32 | resolved=2/32 (6.2%) | rf_all=14/32 (43.8%) | rf_fail=12/30 (40.0%) | non_empty=20/32 (62.5%) | avg_tools=47.7 | exit=2:2 | exit=124:1 | FileEditError:10 | timeout_300s:0
  RESOLVED: ['rich_4077', 'fastapi_14297']
```

ADK validation OK. Both LlmAgent subagents declare gemma-4-e4b-it-qat-w4a16-ct; root SequentialAgent must omit model (schema forbids it). eval_config has exactly sample submission four evaluation keys, no custom keys. Exact Kaggle vLLM0.19.1/TP4 activation remains uncertified: local vLLM0.29-dev/TP1. Bounded clone uses 24 calls,24 turns,3-minute session,30s commands. No Kaggle submission or challenger packaging authorized by this audit. Protected artifacts remain untouched.


## 2026-11-29T21:19:00 — G001_rft_v2 (`exp_G002_rft_v2`) val32 result

| Candidate | Resolved | Right File | Non-Empty | Avg Tools | exit=2 | FileEditError | 300s TO | Solved IDs |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| **onpolicy_v2** (bar) | **5/32** | 53.1% | 68.8% | 34.8 | 3 | — | — | `fastapi_14077`, `fastapi_14297`, `fastapi_14463`, `fastapi_14616`, `rich_3471` |
| **G001** sft82 | **4/32** | — | — | — | — | — | — | `fastapi_14077`, `fastapi_14297`, `rich_3882`, `rich_4077` |
| **G002_rft_v2** (G001+Pass8+Super) | **2/32 (6.2%)** | 43.8% | 62.5% | 47.7 | 2 | 10 | 0 | `fastapi_14297`, `rich_4077` |

- Blend: G00182=51, Pass8=20, Super=6, SuperUpsample=4 → **81** rows / **57** unique tasks / heldout=0.
- Pass@8 harvest: 728/728, 76 passing, 18 solved tasks, 67 eligible, 25 selected (max2/task).
- Lost vs G001: `fastapi_14077`, `rich_3882`. Lost vs onpolicy_v2 also: `fastapi_14463`, `fastapi_14616`, `rich_3471`.
- Failure signature: high avg tools (47.7), FileEditError=10, session timeouts≈8, empty patches≈7 — Super/Pass8 mix likely disrupted onpolicy edit rhythm.
- **Decision:** REJECT for challenger zip. Next: `exp_G002_rft_v2b` = G001 retention + Pass8 only (no Super), prefer ≤22-tool wins, same LoRA recipe, untouched G001 prompt.

### Safety gate activation 2026-11-30T02:22:20.410397+00:00
- Both adapters active via ADK-generated directory LoRA mounts; raw-logit maximum observed deltas: {'exp_G002_rft_v2': 0.75, 'e4b_onpolicy_v2': 0.6875}; base repeat noise0.0. Local vLLM0.29-dev TP1 only, not exact Kaggle0.19.1 TP4 certification.
- After original val32 completed, RFT eval_config bounded to24toolcalls/24turns/3min session/30s commands, max_output_tokens1024, temperature0; prompts unchanged; revalidationOK. Original2/32 score belongs to original uncapped config.
- External six-tool comparison started:16 cached SWE-smith tasks (Pygments14, Click1, charset-normalizer1), all repos outside G001/RFT training.16/16 gold repairs pass;16/16 buggy snapshots fail. No cached Verified/Lite found. Selected by environment validity before evaluated model output; results are a small corpus-specific smoke test.


## 2026-11-30T02:28:56Z — exp_G002_rft_v2b anti-dilution dataset + pipeline queued

- **Do not kill** `vllm-e4b-rft-safety-gate` (Codex 16-task panel in flight). Protected fingerprints OK.
- Dataset fix vs v2 dilution:
  - `G00182 = 82` (100% retention; no patch-hash collapse; includes 2 revoked fastapi_14482 rows)
  - Pass@8 append: **5** new-task short wins only (`tools<=22`, `FileEditError==0`, `malformed==0`, max1/task, 0 Super, 0 heldout)
  - Tasks: `rich_2725`, `rich_3470`, `rich_3518`, `fastapi_14372`, `requests_6644`
  - Total traces **87** / unique tasks **56** (Pass@8 only unlocked 5 new short clean tasks under the strict filter; cannot reach 95–100 without relaxing tools<=22)
  - Untouched G001 prompt sha `41220ceaa8200c008608c20a2c3a67c3d7c84dab300edaecc582acbae8f6630f`
- LoRA recipe: exact G001 `config.yaml` (rank16/alpha32/qkv o_proj/max_len8192)
- Eval budgets (Codex Kaggle-safe): `max_tool_calls/turns=24`, `max_time_minutes=3`, `timeout_seconds=30`
- `run_pipeline.py` PID waiting for Codex gate → train `adapters/exp_G002_rft_v2b/` → ADK → val32(G001+v2b) → gate16(G001+v2b)


### Completed external smoke gate 2026-11-30T02:36:29.213722+00:00

| Policy | Resolved | Right File | Non-Empty | Mean seconds/task |
|---|---:|---:|---:|---:|
| rft | 2/16 | 6/16 | 9/16 | 132.99 |
| onpolicy | 3/16 | 8/16 | 10/16 | 143.20 |

SWE-smith16 (Pygments14, Click1, charset-normalizer1), not Verified/Lite; all repos disjoint from all actual RFT training repos. Shared original RFT prompt, six requested tools, T0/max_output1024/24calls/24turns/3min. Gold controls16pass and buggy controls16fail. Mean seconds include local concurrent harness work and are not a four-L4 serial prediction.
- rft solved: ['pallets__click.fde47b4b.pr_2555', 'pygments__pygments.27649ebb.func_basic__y2fy7fb3']
- onpolicy solved: ['pygments__pygments.27649ebb.func_basic__uv24jeqg', 'pallets__click.fde47b4b.pr_2555', 'pygments__pygments.27649ebb.func_basic__hhmo7irk']
- Raw-logit delta activation passes locally (RFT0.75,onpolicy0.6875; base repeatnoise0), ADK validationOK, exact vLLM0.19.1/TP4 Kaggle certification unavailable. All43 protected fingerprints unchanged. No challenger ZIP created, no Kaggle submission.


## 2026-11-30T04:49:03Z — exp_G002_rft_v2b COMPLETE (REJECT)

### Dataset (anti-dilution)
- G00182=**82** (100% retention; no patch-hash collapse; 0 Super; 0 heldout)
- Pass@8 append: **5** new-task short wins only (`tools≤22`, fee=0, malformed=0, max1): `rich_2725`, `rich_3470`, `rich_3518`, `fastapi_14372`, `requests_6644`
- Total **87** traces / 56 unique tasks (Pass@8 ceiling under strict filter; could not reach 95–100)
- Untouched G001 prompt; LoRA rank16/alpha32/qkv+o_proj/max_len8192; init=`adapters/exp_G001_e4b_sft82`
- train_loss≈2.74 over 24 steps; post-train loss down on 5 probe traces

### ADK / budgets
- `ADK_VALIDATION=OK` for `exp_G001_e4b_sft82_kaggle` + `exp_G002_rft_v2b`
- eval_config: max_tool_calls=24, max_turns=24, max_time_minutes=3.0, timeout_seconds=30
- Protected fingerprints unchanged; never killed `vllm-e4b-rft-safety-gate`

### val32 (Kaggle budgets)

| Candidate | Resolved | Right File | Non-Empty | Avg Tools | FileEditError | Solved |
|---|---:|---:|---:|---:|---:|---|
| **G001** sft82 (kaggle budgets) | **3/32** | 59.4% | 81.2% | 15.7 | 6 | `rich_4077`, `fastapi_14077`, `rich_3067` |
| **G002_rft_v2b** | **0/32** | 25.0% | 43.8% | 19.4 | 7 | — |
| G002_rft_v2 (prior, uncapped then audited) | 2/32 | 43.8% | 62.5% | 47.7 | 10 | `fastapi_14297`, `rich_4077` |
| onpolicy_v2 (bar) | 5/32 | 53.1% | 68.8% | 34.8 | — | 5 ids |

### SWE-smith 16-task external panel (same budgets)

| Policy | Resolved | Solved IDs |
|---|---:|---|
| **G001** (this run) | **4/16** | `y2fy7fb3`, `click.pr_2555`, `hhmo7irk`, `uv24jeqg` |
| **G002_rft_v2b** | **3/16** | `y2fy7fb3`, `click.pr_2555`, `uv24jeqg` |
| Codex rft_v2 | 2/16 | `click.pr_2555`, `y2fy7fb3` |
| Codex onpolicy_v2 | 3/16 | `uv24jeqg`, `click.pr_2555`, `hhmo7irk` |

### Decision
**REJECT** v2b for challenger. Keeping all 82 (incl. ~30 duplicate-task pairs + 2 revoked) + 5 Pass8 **destroyed val32** (0/32) while external panel stayed mediocre. Failure mode: many turn-budget hits + empty patches; lost all G001 kaggle solves.

### Next (highest leverage)
- Prefer **unique-task G001 retention (51)** + short Pass8 (no Super, no revoked), 1 epoch / lower LR — test whether duplicate-heavy 82 was the poison.
- Or delta-only LoRA on the 5 Pass8 wins from frozen G001 with tiny LR.



## 2026-11-30T06:41:50Z — exp_G002_rft_v2c REJECT; delta5 started

- v2c = unique shortest non-revoked G001 (**50**) + same 5 short Pass8, no Super → usable only **35/55** under max_len8192
- val32 Kaggle budgets: **1/32** (`fastapi_14463`); RF 43.8%; still << G001's 3/32 and onpolicy 5/32
- Conclusion: continued RFT from G001 on Pass8 blends remains toxic under 24/24/3min budgets
- Next: `exp_G002_rft_delta5` = **only** the 5 Pass8 wins, 1 epoch, lr=1e-5 from G001 init (minimal delta)



## 2026-11-30T07:48:14Z — RFT line wrap (v2b/v2c/delta5)

### Requested v2b deliverables (DONE)
- Dataset: G00182=82 + 5 short new Pass8 (tools≤22, fee0, mal0); no Super; ADK OK; budgets 24/24/3min/30s
- Trained `adapters/exp_G002_rft_v2b/` (rank16/α32/qkv+o / 8192)
- Eval both G001 + v2b on full val32 + SWE-smith 16 panel

### Scoreboard (Kaggle budgets unless noted)

| Candidate | val32 | gate16 | Notes |
|---|---:|---:|---|
| G001 sft82 | **3/32** | **4/16** | budgets; solves `rich_4077`,`fastapi_14077`,`rich_3067` |
| G002_rft_v2b (82+5) | **0/32** | **3/16** | REJECT — turns-budget thrash / empty patches |
| G002_rft_v2c (50+5) | **1/32** | — | REJECT |
| G002_rft_delta5 (5 only) | **2/32** | — | near-G001; lost `fastapi_14077` |
| G002_rft_v2 prior | 2/32 | 2/16 | Super blend; REJECT |
| onpolicy_v2 (bar) | 5/32 | 3/16 | still champion |

### Decision
Stop Pass8→RFT continuations from G001 under these budgets — they do not beat G001 and collapse localization. Protected assets untouched; Codex gate container was never killed. No challenger zip.

### Next highest-leverage (outside this RFT trap)
1. Re-eval **onpolicy_v2** on val32 under the same 24/24/3min budgets for a fair bar.
2. Or inference-only / TTC work that does not further SFT G001.



## 2026-11-30T08:24:16Z — Budget apples-to-apples: onpolicy also collapses

Re-ran **onpolicy_v2** on full val32 with Codex Kaggle bounds (24 tools / 24 turns / 3 min / 30s cmd):

| Candidate | val32 @ Kaggle budgets | Prior uncapped/loose |
|---|---:|---:|
| **G001** sft82 | **3/32** | 4/32 |
| **onpolicy_v2** | **2/32** (`fastapi_14616`, `rich_3067`) | **5/32** |
| G002_rft_v2b | 0/32 | — |
| G002_rft_delta5 | 2/32 | — |

**Implication:** the 5/32 onpolicy bar was budget-inflated. Under the safety-gate budgets G001 is currently the best local adapter on val32 (3/32) and also led the 16-task external panel (4/16 vs onpolicy 3/16). Further G001+Pass8 RFT remains a dead end. Protected fingerprints OK; no challenger zip.



## 2026-11-30T08:25:26Z — OVERNIGHT START Phase0 anchors LOCKED

GPU free; no in-flight vLLM. Protected fingerprints OK (43). Proceeding overnight ladder without Kaggle submit / no asset destruction.

### Phase 0 final anchors (Kaggle bounds 24/24/3min/30s)

| Candidate | val32 | ext16 | Notes |
|---|---:|---:|---|
| **G001** `exp_G001_e4b_sft82` | **3/32** | **4/16** | strongest bounded single adapter |
| **onpolicy_v2** | **2/32** | **3/16** | Codex gate panel; val32 re-run overnight prior |
| **exp_G002_rft_v2b** | **0/32** | **3/16** | REJECT for promotion |

val32 details:
- G001: `exp_G001_e4b_sft82_kaggle: n=32 | resolved=3/32 (9.4%) | rf_all=19/32 (59.4%) | rf_fail=16/29 (55.2%) | non_empty=26/32 (81.2%) | avg_tools=15.7 | exit=2:1 | exit=124:2 | FileEditError:6 | timeout_300s:0`
- v2b: `exp_G002_rft_v2b: n=32 | resolved=0/32 (0.0%) | rf_all=8/32 (25.0%) | rf_fail=8/32 (25.0%) | non_empty=14/32 (43.8%) | avg_tools=19.4 | exit=2:1 | exit=124:1 | FileEditError:7 | timeout_300s:0`
- onpolicy: `exp_onpolicy_v2_kaggle: n=32 | resolved=2/32 (6.2%) | rf_all=16/32 (50.0%) | rf_fail=14/30 (46.7%) | non_empty=23/32 (71.9%) | avg_tools=18.1 | exit=2:2 | exit=124:1 | FileEditError:4 | timeout_300s:0`

ext16 solved:
- G001: see score_gate16_g001.txt → 4/16
- v2b: 3/16
- onpolicy (Codex): ['pygments__pygments.27649ebb.func_basic__uv24jeqg', 'pallets__click.fde47b4b.pr_2555', 'pygments__pygments.27649ebb.func_basic__hhmo7irk']
- rft_v2 (Codex): ['pallets__click.fde47b4b.pr_2555', 'pygments__pygments.27649ebb.func_basic__y2fy7fb3']

**Strongest init for G003 Pass@6 teacher/sampler: G001** (best val32+ext16 combined 7 vs onpolicy 5 vs v2b 3).



## 2026-11-30T15:59:57Z — Kaggle submit (user-ordered)

- Artifact: `submission_e4b_challenger.zip` (uploaded as required filename `submission.zip` via /tmp copy; **repo `submission.zip` untouched**)
- sha256: `4d7c43c6c2bd6a298f5754e27c0238bb7fc34bb108d099a7c7ac6983bfd564c6`
- Candidate: `exp_G001_e4b_sft82_kaggle` (24/24/3min/30s) — local `3/32` + `4/16` = `7/48`
- Kaggle ref: **59165460**
- Timestamp: **2026-11-30 15:59:42.840000 UTC**
- Status at submit: `SubmissionStatus.PENDING`
- Message: `exp_G001_e4b_sft82_kaggle (24/24/3min/30s): val32 3/32 + ext16 4/16 = 7/48 [sha256:4d7c43c6]`
- Note: CLI reported `0 submissions remaining today` after this upload.
- Protected fingerprints: unchanged.


## 2026-11-30T16:10:22Z — G003 crossrepo RFT ingest

- Dataset: 106 traces (82 G001 + 14 Pass@8 + 10 SWE); heldout/ext16 overlap=0; revocation matches=0
- Train: G001-matched LoRA (r16/α32/qkv+o/max_len8192/lr2e-5); **max_steps=22**; checkpoints at 16 (0.75x) and 22 (1.0x)
- ADK_VALIDATION=OK; max|Δlogit| final=0.5625
- **val32 final:** 2/32 (rich_4077, fastapi_14077) | rf 53.1% | nonempty 68.8% | avg_tools 20.0
- **val32 ckpt-16:** 0/32 (sharper ckpt worse — do not promote)
- **ext16 final:** 3/16 (pygments…l0w8mf0u, …hhmo7irk, …uv24jeqg)
- Combined: **5/48** — does **not** beat locked challenger 7/48 → no overwrite of `submission_e4b_challenger.zip`


## 2026-11-30T17:13:16Z — Morning brief (final)

# Morning Brief — 2026-11-30 17:13 UTC

## Kaggle submission (user-ordered)
- Local artifact: `submission_e4b_challenger.zip`
- sha256: `4d7c43c6c2bd6a298f5754e27c0238bb7fc34bb108d099a7c7ac6983bfd564c6`
- Candidate: bounded G001 (`exp_G001_e4b_sft82_kaggle`, 24/24/3min/30s) = **7/48**
- Uploaded as required filename `submission.zip` via `/tmp` copy; **repo `submission.zip` untouched**
- Kaggle ref: **59165460** @ `2026-11-30 15:59:42.840000` — status **PENDING** (still pending at brief time)
- Message includes sha256 prefix `4d7c43c6`
- No further auto-uploads. G003/G004 did not beat 7/48.

## Comparison table

| Candidate | val32 | ext16 | Combined /48 | Right File % | Non-Empty % | Avg Tools | Mean Sec/Task | Gate Status | Solved IDs |
|---|---:|---:|---:|---:|---:|---:|---:|---|---|
| G001 (challenger) | 3/32 | 4/16 | 7/48 | 59.4% | 81.2% | 15.7 | — | ADK_OK + Δlogit=0.375; Kaggle ref 59165460 PENDING | rich_4077, fastapi_14077, rich_3067 |
| onpolicy_v2 (bounded) | 2/32 | 3/16 | 5/48 | 50.0% | 71.9% | 18.1 | — | ADK_OK | fastapi_14616, rich_3067 |
| G002_rft_v2b | 0/32 | 3/16 | 3/48 | 25.0% | 43.8% | 19.4 | — | ADK_OK | — |
| G003_crossrepo_rft (final/22) | 2/32 | 3/16 | 5/48 | 53.1% | 68.8% | 20.0 | — | ADK_OK + Δlogit=0.5625; no promote (5/48 < 7/48) | rich_4077, fastapi_14077 |
| G003 ckpt-16 (0.75x) | 0/32 | — | 0/48* | 40.6% | 62.5% | 20.1 | — | val32 only; worse than final | — |
| G004_tight_dual (G001→clean→onpolicy) | 2/32 | 4/16 | 6/48 | 56.2% | 75.0% | 15.4 | — | ADK_OK + max|Δlogit|=0.6875; no promote (val32 2<3; 6/48≤7/48) | fastapi_14297, fastapi_14077 |

## Decision
- **Best local combined under Kaggle budgets: G001 at 7/48** (also the submitted challenger).
- G003 final 2/32+3/16=5/48; ckpt-16 0/32 — no promote.
- G004 dual 2/32+4/16=6/48 — matches ext16 of G001 but loses on val32; no promote / no overwrite of challenger zip.
- Challenger sha256 confirmed: `4d7c43c6c2bd6a298f5754e27c0238bb7fc34bb108d099a7c7ac6983bfd564c6`

## Safety
- Protected assets fingerprints unchanged.
- No additional Kaggle submits after the single user-ordered G001 upload.



## 2026-11-30T18:30:19Z — G001 tool syntax guard

- Prompts: 100% byte-identical to G001; frozen adapter `exp_G001_e4b_sft82`
- Budgets: 24/24/3min/30s; ADK_OK; max|Δlogit|=0.375
- Guard: first `submit_patch` rejected on `ast.parse` SyntaxError in modified `.py` (Python monkeypatch; prompts untouched)
- **val32 3/32** (fastapi_14463, rich_4077, rich_3067) | rf 62.5% | nonempty 78.1% | avg_tools 16.5
- **ext16 4/16** → **combined 7/48** (ties locked challenger; no promote)
- Note: solved set differs from baseline G001 (gained fastapi_14463, lost fastapi_14077)


## 2026-11-30T19:34:48Z — scorecards + arm4_2 /48 queued

- Wrote `experiments/scorecards/` (arm4_2, onpolicy_v2, clean59, G001 challenger, budget_28) with local vs Kaggle vs expected.
- **onpolicy_v2** already has full bounded local **2/32 + 3/16 = 5/48** ↔ Kaggle **0.01** — no re-run (protected).
- **arm4_2** local /48 queued behind clean59 (`watch_clean59_then_arm4_2.sh`) to calibrate Kaggle **0.05**.
- clean59 still running for Kaggle **0.08** local anchor.


## 2026-11-30T20:19:33Z — clean59 Kaggle-0.08 local /48

- Same protocol as submitted G001 challenger (24/24/3min/30s, val32+ext16)
- Source: `submissions/e4b_ttc_arm4_2_clean59` + frozen `adapters/e4b_clean59_v1`
- **val32 0/32** | **ext16 4/16** | **combined 4/48**
- Solved val32: []
- Solved ext16: ['pygments__pygments.27649ebb.func_basic__y2fy7fb3', 'pallets__click.fde47b4b.pr_2555', 'pygments__pygments.27649ebb.func_basic__hhmo7irk', 'pygments__pygments.27649ebb.func_basic__uv24jeqg']
- vs G001 local baseline **7/48**


## 2026-11-30T21:04:49Z — arm4_2 Kaggle-0.05 local /48

- No LoRA SequentialAgent; budgets 24/24/3min/30s; sampling 0.1/0.4 unchanged
- **val32 3/32** | **ext16 3/16** | **combined 6/48**
- Kaggle public **0.05** | scorecard `experiments/scorecards/e4b_ttc_arm4_2.md`
- Solved val32: ['fastapi_14360', 'fastapi_14616', 'fastapi_14077']
- Solved ext16: ['pallets__click.fde47b4b.pr_2555', 'pygments__pygments.27649ebb.func_basic__hhmo7irk', 'pygments__pygments.27649ebb.func_basic__uv24jeqg']


## 2026-11-30T21:27:59Z — ladder b34_guards STARTED

- E4B-only 4-step zero-overfit ladder launched (`experiments/exp_ladder_b34_guards/run_ladder.py`)
- Step1 `exp_G001_b34_6tools_guards`: 34/34/4.5m/30s, 6 tools, loop-breaker + ast.parse, G001 LoRA untouched prompts
- Then think1024/out8192 → clean59_b34 (frozen 0.08 LoRA kept) → hybrid diff_reviewer
- Promote `submission_e4b_challenger.zip` only if strictly >8/48 + SAFE; **no Kaggle upload**
- Protected assets asserted; no new LoRA train; no 31B


## 2026-11-30T21:30:38Z — portable b35 ladder STARTED

- Stopped prior host-guard ladder (non-portable sitecustomize). Replaced with **submission.zip-portable** 5-step ladder.
- `experiments/exp_ladder_b35_portable/run_ladder.py` — no host harness patches; E4B only; no new LoRA; no Kaggle upload.
- Steps: G001 b35 T=0.2 → G001 calibrated T=1.0/top_k=64 → clean59 no-LoRA calibrated → clean59+repolens/patchcheck skills → hybrid G001+diff_reviewer.
- Promote `submission_e4b_challenger.zip` only if >8/48 (or 8/48 with lower FEE) + SAFE; never touch `submission.zip` / best / onpolicy / G001 adapter bytes.


## 2026-12-01T13:35:41Z — bank Step4 + start v2_lowfee eval

- Banked `exp_clean59_skills_repolens_patchcheck` (8/48, FEE22, SAFE 5.99h) into `submission_e4b_challenger.zip`
- Building/evaluating `exp_clean59_skills_v2_lowfee` (no LoRA; locate/edit discipline/twin-path fixes)
- Promote v2 over Step4 only if >=8/48, ext>=4, SAFE, and FEE < 22; no auto Kaggle upload


## 2026-12-01T14:52:44Z — Kaggle upload (user-authorized)

- Candidate: `exp_clean59_skills_repolens_patchcheck` (No-LoRA **8/48**, FEE 22, 5.99h SAFE)
- sha256 verified: `ba0ba4c6b1349937f1eb29cad9baa10c7a738acc5a82f093494aeaec98223ff4`
- Staged via `/tmp/submission.zip` only; **repo `submission.zip` / `submission_e4b_best.zip` untouched**
- Kaggle ref: **59211382** @ `2026-12-01 14:52:36.053000` — status **PENDING**
- Message: `exp_clean59_skills_repolens_patchcheck no-LoRA 8/48 SAFE [ba0ba4c6]`
- Note after submit: **0 submissions remaining today**
- Prior G001 ref 59165460 now shows COMPLETE publicScore **0.03**


## 2026-12-01T15:14:39Z — Phase1 Kaggle re-submit attempt

- sha256 verified OK: `ba0ba4c6b1349937f1eb29cad9baa10c7a738acc5a82f093494aeaec98223ff4`
- Staged `/tmp/submission.zip`; Kaggle CLI returned **400 Bad Request** (CreateSubmission)
- Existing queue entry already present: ref **59211382** @ `2026-12-01 14:52:36.053000` PENDING — same candidate/message `[ba0ba4c6]`
- Interpretation: daily quota already used by 59211382; no new Ref created
- Repo `submission.zip` / `submission_e4b_best.zip` / Step4 dir untouched


## 2026-12-01T20:36:01Z — Phase1 slot + Phase2 skills ablations A–D

- Phase1: sha `ba0ba4c6…` verified; re-submit 400 quota; queue Ref **59211382** PENDING holds today's slot.
- Phase2 no-LoRA E4B-only ablations vs untouched Step4 control (`8/48` FEE22 SAFE):
  - A b28: **5/48** (1+4) FEE20
  - B t02: **5/48** (2+3) FEE22
  - C repolens_tests: **5/48** (1+4) FEE20
  - D auditor: **3/48** (0+3) FEE21 (re-ran after removing literal `adapter: none`)
- No promote; challenger zip unchanged `ba0ba4c6…`. Protected assets + control tree untouched. No auto-upload.


## 2026-12-02T00:00:14Z — Overnight Step4 additive EXP1/2/(3) launched

- E4B-only no-LoRA; no Kaggle upload; challenger `ba0ba4c6` + control + adapters protected.
- EXP1 `exp_clean59_skills_v3_repro_stop` (prompt-only repro+single-submit)
- EXP2 `exp_clean59_skills_bestof2` (fixer_a/fixer_b/selector, budgets 42/42/5.5)
- EXP3 combine only if EXP1 or EXP2 >=8/48 SAFE
- Promote only if >=9/48 with ext16>=4 and SAFE<=9.5h
- Runner: `experiments/exp_clean59_skills_overnight/run_overnight.py`


## 2026-12-02T02:31:50Z — Queued 7checks overnight (waiting on EXP2 GPU)

- Did **not** interrupt `exp_clean59_skills_overnight` EXP2 ext16.
- Queued `experiments/exp_clean59_skills_7checks_overnight/run_7checks.py` (pid waiter) to start when GPU free.
- O1 `exp_clean59_skills_7checks`: verify.py 7-gate only; prompts/agent/sampling/eval/repolens untouched.
- O2 `..._smartlocate`: + traceback/symbol-ranked locate.py (same JSON hit schema).
- O3 `..._b40`: budgets 40/40/5.0/30 on better of O1/O2 (or O1 if both <8).
- Promote only if beats Step4 (>=9/48+ext16>=4 OR 8/48+ext16>=4+FEE<22) SAFE; no Kaggle upload; challenger `ba0ba4c6` protected until then.


## 2026-12-02T14:43:18Z — exp_clean59_v2_noskills eval done (no upload)

- CPU diff: clean59 vs arm4_2 prompts identical; clean59's only package delta is LoRA `e4b_clean59_v1`. Local 0+4=4/48↔0.08; arm4_2 3+3=6/48↔0.05.
- Built no-LoRA/no-skills `exp_clean59_v2_noskills` (6tools, b28, T=0.2+thoughts).
- Result: **1/32 + 4/16 = 5/48**, FEE13, **4.70h SAFE**. Preserved clean59's 4 ext16 IDs.
- Gate (>=6/48 + ext16>=4) **not met** → **no Kaggle upload**. Protected zips untouched.


## 2026-12-02T17:09:07Z — today Kaggle slot (retry OK after filename 400)

### Local comparison
| Candidate | val32 | ext16 | Total /48 | FEE | 120h | Flag |
|---|---:|---:|---:|---:|---:|---|
| `exp_clean59_v2_noskills` | 1/32 | 4/16 | **5/48** | 13 | 4.70h | SAFE |
| `exp_clean59_lora_b28_6tools` (Δlogit=0.375) | 1/32 | 4/16 | **5/48** | 13 | 5.19h | SAFE |

- LoRA candidate tied 5/48 (did not hit >=6/48 gate) → uploaded **v2_noskills** fallback.
- Package `/tmp/submission_final_today.zip` sha256=`9d4ab779eddd6a1036103c06e673e38d2e6596337f2730f2b8daad44e323b0c9`
- First CLI attempt with non-`submission.zip` filename returned **400**; restaged as `/tmp/submission.zip` and resubmitted.
- Kaggle Ref **59263492** @ `2026-12-02 17:08:59.473000` — status **PENDING**
- Message: `exp_clean59_v2_noskills noLoRA 6tools b28 T02 5/48 SAFE [9d4ab779]`
- Protected assets + `exp_clean59_v2_noskills/` + adapters untouched; repo `submission.zip`/`challenger` unchanged.
