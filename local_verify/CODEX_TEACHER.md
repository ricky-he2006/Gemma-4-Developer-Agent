# Blind Codex teacher sweep

Run from the project root. To keep the sweep alive across account usage limit
resets, use the supervisor. It waits only when the provider returns a limit
error and resumes the same attempt number after the indicated reset:

```bash
python3 -u local_verify/codex_teacher_supervisor.py 3
```

For a single bounded pass, run `python3 -u local_verify/codex_teacher_sweep.py
--workers 6` and then `python3 local_verify/codex_teacher_finalize.py`.

The first command resumes automatically. It skips verified solved tasks and
tasks with three finished attempts, and finalizes interrupted attempts without
resuming their solver context. A process lock prevents duplicate coordinators.
The second command refreshes evidence indexes, classifies evaluation failures,
exports verified trajectories, and writes the final report. Neither trains.

Outputs live only under `results/codex_teacher/`. Existing submissions,
adapters, Qwen results, and frozen baseline results are read-only inputs.
Eligibility comes from the frozen development split, subtracting every
validation task and the explicit Rich4 exclusions.

Each solver receives an exact-base Git tree with later history removed, the
problem statement, repository identity, offline dependencies, and the Codex
CLI's normal shell/file tools. Containers have no network interface, Docker
socket, task-data mount, previous-attempt mount, host home, or host credentials.
The only host channel is a Unix socket accepting model-inference requests;
the broker rejects web/computer tools. No browsing or dependency downloads
are performed. The broker uses existing local Codex authentication without
exposing it to the container.

Each retry is a new container, Git baseline, CLI process, and ephemeral Codex
home. Maximum: three solver attempts per task. Infrastructure startups that
never provided working tools are retained separately and do not consume a
solver attempt. Once a hidden evaluator reports resolved, no further attempt
is launched. If an environment correction verifies several already-completed
attempts, all remain preserved and candidate selection compares their evidence.

The private evaluator starts only after the solver container has ended. It
gets the candidate diff and hidden test patch, with the gold patch omitted.
It runs the existing harness's protected-file and pytest scoring behavior in
a separate offline container. Teacher-only setup corrects core dependency
resolution using existing local wheels and repackages genuine pure Python
dependencies already installed in a local container. Shared harness files
are not changed. Original evaluation logs remain preserved after corrections.

Per attempt: `solver_prompt.txt`, `trajectory.jsonl`, `stderr.log`, `setup.log`,
`inference/*.request.json`, `inference/*.response.sse`, `final.diff`,
`metadata.json`, `status.json`, and `hidden_eval/`. The raw inference stream
and CLI events preserve visible model messages, tool invocations, commands,
outputs, and edits. `files_inspected` is an index of paths in completed read
commands; its supporting commands/outputs remain available for audit.

Expected CLI submission is a completed final response with the patch left in
the working tree. `submit_patch_occurred` is separate from that final response.
A verified edited trajectory with real pytest remains solution eligible even
without final submission, while end-to-end eligibility additionally requires
the expected final response. Dataset exports contain visible solver records
and candidate patches; hidden test patches and gold patches are excluded.

`frozen_baselines.json` contains development-only outcome rows and source
digests, not prior solutions or trajectories. Historical baselines are not
rerun. Comparisons report common-task coverage, including a separate comparison
against the first three Qwen attempts where available.

Missing offline dependencies are reported as infrastructure/collection limits,
not silently treated as assertion failures or replaced by fake dependencies.
