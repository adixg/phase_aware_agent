# Examples

Small, ready-to-run demos of what the repository does. Run them from the repository root after the setup in the main
README (`pip install -r requirements.txt && pip install -e .`). Examples 1 and 4 need the trace: run `make data` once.

| Example | What it shows | Time | Needs |
|---|---|---|---|
| `python examples/01_edf_vs_fcfs.py` | EDF against vLLM's first-come order and CacheWise on one real trace day, with and without a CPU tier, next to the report's numbers | ~1 min | `make data` |
| `bash examples/02_real_vllm.sh` | the nine real-vLLM runs scored against their deadlines, next to the simulator's predictions (Table 9) | seconds | nothing |
| `bash examples/03_scheduler_animation.sh` | an animation of the scheduler's rules on a toy workload (`examples/out/scheduler.gif`) | seconds | nothing |
| `python examples/04_forecast.py` | the rollout forecaster's predictions of a session's remaining time against the truth, and its overall error | ~20 s | `make data` |
