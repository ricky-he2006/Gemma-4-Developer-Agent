from pathlib import Path
R=Path.cwd();O=R/'experiments/exp_G002_rft_v2_gate'
s=(R/'local_verify/run_agent.py').read_text().replace('ROOT = Path(__file__).resolve().parents[1]','ROOT = Path(__file__).resolve().parents[2]')
s=s.replace('    tasks = load_tasks(PKG / "tasks.jsonl")','''    import dataclasses
    from swegemma.models.task import Task
    class ExternalTask(Task):
        def __init__(self,row):
            object.__setattr__(self,"_target_files",row["test_files"])
            super().__init__(**{k:v for k,v in row.items() if k in {f.name for f in dataclasses.fields(Task)}})
        @property
        def test_files(self): return self._target_files
    tasks = [ExternalTask(json.loads(l)) for l in (ROOT/"experiments/exp_G002_rft_v2_gate/repo_disjoint_tasks.jsonl").read_text().splitlines() if l.strip()]''')
s=s.replace('tasks_path=PKG / "tasks.jsonl"','tasks_path=ROOT / "experiments/exp_G002_rft_v2_gate/repo_disjoint_tasks.jsonl"').replace('snapshots_dir=PKG / "snapshots"','snapshots_dir=ROOT / "results/swesmith_distill/snapshots"')
(O/'run_external.py').write_text(s)
