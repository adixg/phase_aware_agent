# When Does Prediction Help Deadline-Aware Serving of LLM Agent Sessions?

Aditya Ghosh, Mallika Lakshminarayan, Andrew Park. CS 8803 SMR final project, Georgia Tech, Fall 2026.

LLM agents run as sessions: a model call asks for tools, the tools run, and the next call carries the whole
conversation so far. This repository asks whether forecasting a session's next tool, the tool's duration and the
time the session still needs helps a server that promises each session a deadline. It contains:

- a trace-replay simulator of vLLM serving agent sessions under limited KV-cache memory (`analysis/replay/`),
  fitted to vLLM on an NVIDIA L40S and checked against real vLLM runs;
- the scheduling policies compared in the report (FCFS, Autellix-style LAS, Continuum, CacheWise, SRPT, least
  slack, EDF, and EDF with forecast-driven give-up and backfill) and the scripts that sweep them;
- the real-vLLM runs of every policy on PACE (`scripts/pressure_replay.*`, results in `results/traces/`);
- online predictors of the next tool, the tool round's duration and a session's time left, with a
  pre-registered evaluation protocol (`analysis/dag/`, `prediction/`);
- oracle experiments on where future knowledge helps (`analysis/oracle_experiments/`).

The report is `TODO: add report.pdf`.

## Headline results and how to reproduce them

| # | Claim (report section) | Command | GPU? | Time |
|---|---|---|---|---|
| C1 | Deadline order (EDF) serves 5.7 sessions/h per L40S at 90% on time, 1.5x the best prior scheduler (LAS 3.8, CacheWise 3.6) and 3.4x vLLM's default (1.7) (§6.4, goodput figure) | `TODO: experiments/c1_ordering.sh` | no | TODO |
| C2 | On real vLLM, EDF meets 99.0% of deadlines against 79.2% for CacheWise and 5.2% for FCFS; the simulator predicts all nine policies within 7.3 points (§6.2, Table 9, Figure 6) | `python scripts/compare_vllm_edf.py results/traces/pressure-741827*` | no (re-scores the shipped runs) | seconds |
| C3 | Forecast-driven give-up gains up to 7.8 points only with near-perfect forecasts; the real rollout forecaster (sigma 1.77) is 1.8 / 1.4 points below EDF (§7, Figure 7) | `TODO: experiments/c3_forecast_error.sh` | no | TODO |
| C4 | Predictor gates: next tool +5.8% Brier, time left +7.5% CRPS over their baselines (§5.3, Table 4) | see [Predictors](#predictors) | no | TODO |
| C5 | Oracle experiments: at load 1.1 with a 1M-token pool, oracle LLF gains 42.91 points over history-based LLF (`analysis/oracle_experiments/FINDINGS.md`) | see [Oracle experiments](#oracle-experiments) | no | ~1 min |

Every figure can also be redrawn in seconds from the result files shipped in `results/` (TODO: `make figures`).

## Getting started (about 15 minutes)

Requirements: Linux or macOS, Python 3.10 or newer, about 16 GB of RAM and 5 GB of disk for the trace. No GPU is
needed except to rerun the real-vLLM experiments.

```bash
git clone TODO-course-repo-url phase_aware_agent && cd phase_aware_agent
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt && pip install -e .
python -m pytest tests                     # 311 tests, under a minute
python scripts/compare_vllm_edf.py results/traces/pressure-741827*   # claim C2, prints Table 9
```

The last command prints, for each policy, the share of sessions on time on real vLLM next to the simulator's
prediction; it should match Table 9 of the report exactly.

TODO: `examples/` with ready-to-run demos (EDF against FCFS on one trace day, scoring the real-vLLM runs, the
scheduler animation, a forecaster query).

## Data

The FreeInference agentic trace (Harvard MadSys, CC BY 4.0) is downloaded from Hugging Face at a pinned revision:

```bash
python -c "from huggingface_hub import snapshot_download as d; d('harvardMadsys/freeinference_agentic_trace', repo_type='dataset', revision='bb26cf72c9c20f2b05f765d88548156a74d3c253', local_dir='data/freeinference', allow_patterns=['release/*/manifest.json','release/*/traces/*'])"
```

The simulator reads one compact file per release week and day, made by `analysis/replay/extract.py`
(`release/WEEK/traces/DAY.jsonl.zst` to `compact/WEEK__DAY.json`). TODO: `experiments/prepare_data.sh` that runs it
for every day, and the time it takes.

Splits, all in time order: history tables for the scheduling policies come from May 17 - Jul 11; the scheduling
results replay Aug 23 - Sep 1; the real-vLLM runs replay Aug 16; Sep 2 - 5 is never used. The predictors' splits
are in §5.1 of the report.

## Detailed instructions

### C1: deadline-aware ordering (simulator)

TODO: the sweep behind the load curves and the goodput figure (9 policies, loads 0.3 - 1.3, with and without a
CPU tier, Aug 23 - Sep 1, L40S step engine, 458K-token KV pool, deadline 4x), its runtime and RAM, and a quick mode.

Spot check, about a minute on 12 cores: EDF, FCFS and CacheWise at load 0.9 on the test days, with and without a
CPU tier.

```bash
python -m analysis.replay.burst_eval --engine steps --slots 8 --load-basis mean --window 3600 \
  --kv 457824 --max-prompt 457824 --scales 4 --tiers "recompute;CPU tier 3.2x, shared link" --workers 12 \
  --loads 0.9 --bursts 1 --days 2026-08-23,2026-08-24,2026-08-25,2026-08-26,2026-08-27,2026-08-28,2026-08-29,2026-08-30,2026-08-31,2026-09-01 \
  --schedulers "EDF + LRU;FCFS + LRU (vLLM);CacheWise" --out c1_check.jsonl
```

Expected share of sessions on time (weighted over the ten days): with a CPU tier EDF 95.5, CacheWise 85.5,
FCFS 23.0; without one EDF 49.1, CacheWise 54.7, FCFS 4.2. Use fewer `--workers` on machines with less than 16 GB
of RAM.

### C2: the simulator against real vLLM

`scripts/compare_vllm_edf.py` re-scores the nine real-vLLM runs in `results/traces/pressure-74182*` (one L40S,
Qwen2.5-7B-Instruct, vLLM 0.31, 125K-token KV pool, 96 sessions and 3,936 requests from Aug 16, scaled by 1/16)
and prints the simulator's prediction for each (`workloads/pressure_2026-08-16.sim_prediction.json`, made by
`scripts/predict_vllm_policies.py`). `scripts/report_validation_figure.py` draws Figure 6.

To rerun a policy on real vLLM (SLURM, one L40S, about 20 - 70 minutes):

```bash
POLICY=edf sbatch scripts/pressure_replay.sbatch      # or: scripts/submit_vllm_policies.sh for all nine
```

The step-engine cost model is fitted from `scripts/step_profile.sbatch` (vLLM step timings) by
`scripts/step_fit.py`; its constants are Table 8 of the report.

### C3: how accurate the forecasts must be

TODO: the forecast-error sweep (synthetic error sigma 0 - 1.6, and the rollout forecaster), its runtime, and the
rollout forecasts it reads (`data/herfc/rollout.jsonl`, 144 MB): where to download them or how to regenerate them.

### Predictors

TODO (Mallika): the commands that reproduce Table 4 and the model comparison, with their runtimes. Verified on
this branch so far:

```bash
pip install -e ".[predictors]"
python -m analysis.dag.build --week all --out data/freeinference/dag_all   # ~2 min, 2 GB RAM
python -m analysis.dag.online  data/freeinference/dag_all                  # 2,171,252 request events
python -m analysis.dag.session data/freeinference/dag_all                  # 77,955 user turns
python -m analysis.dag.tool_eval_16w --tune                                # picks P1's chain, ~3 min
python -m prediction.compare.run --leaderboard                             # Tables 6 and 7
```

Validation (`--validate`) reads each validation week once per model by design, and its results are committed in
`prediction/compare/results/` and `analysis/dag/`; see `analysis/dag/README.md` and `prediction/compare/README.md`.

### Oracle experiments

TODO (Andrew): how to build the `milestone-preprocessed/validation` input of the DAG replays. The sensitivity,
ablation and follow-up experiments run on a frozen copy of the simulator (commit a3dbeae); see
`analysis/oracle_experiments/README.md`. The sensitivity run reproduces `FINDINGS.md` exactly in about 15 seconds.

## Repository layout

| Path | What it is |
|---|---|
| `analysis/replay/` | the simulator (`sim.py`), the scheduling sweeps (`burst_eval.py`, `run_gate.py`), trace extraction for FreeInference, Copilot and SemiAnalysis |
| `scripts/` | real-vLLM runs on PACE, step-engine profiling and fit, priorities for vLLM's scheduler, figures |
| `results/traces/` | raw outputs of the real-vLLM and profiling runs (one folder per SLURM job) |
| `workloads/` | the scaled Aug 16 workload of the real-vLLM runs, its per-policy priorities and the simulator's prediction |
| `analysis/dag/`, `prediction/` | trace rows, predictors, their pre-registered evaluation and the model comparison |
| `analysis/oracle_experiments/` | oracle sensitivity, ablation and DAG-replay experiments |
| `analysis/external_traces/` | tool-latency and session-sequence analysis of the TraceLab coding-agent traces (UW SyFI Lab) |
| `serving/` | vLLM metrics poller and tracer used by the real-vLLM replays |
| `tests/` | unit tests (`python -m pytest tests`) |
| `legacy/` | the first project phase: a RAG agent and its tracing harness, not used by the report |

## Who did what

The commit history keeps every branch the three of us worked on; `git shortlog -sn` counts commits per person
(`.mailmap` merges the names each of us committed under). The report's Statement of Collaborator Contribution
describes each person's work.
