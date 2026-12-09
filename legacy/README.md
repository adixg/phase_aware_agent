# Legacy: the first project phase

Before the project moved to serving agent sessions from production traces, it built and traced its own agent: a
LangGraph ReAct agent doing retrieval-augmented question answering (`agent/`), a phase-labeled tracer and vLLM
metrics poller (`serving/`, still used by the real-vLLM replays and kept at the repository root), a slice runner
for PACE (`scripts/run_slice.py`, `scripts/run_slice.sbatch`), an allocation probe (`scripts/probe/`) and loaders
for the AgenticRAGTracer, HotpotQA, MuSiQue and calculator workloads. None of the report's results use this code;
it is kept for the project's history. `FIRST_PHASE_README.md` is the README from that phase. Files were moved here with `git mv`, so `git log --follow` shows their
history.

Run from the repository root, with `legacy/` and the root on the import path:

```bash
pip install -e ".[legacy,test]"
PYTHONPATH=legacy:. python legacy/scripts/fetch_workloads.py            # the four workloads into data/
PYTHONPATH=legacy:. python -m agent.run_one --workload calculator --index 0
PYTHONPATH=legacy:. python legacy/scripts/run_slice.py --llm mock --limit 3
PYTHONPATH=legacy:. python -m pytest legacy/tests
```
