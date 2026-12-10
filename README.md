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
| C1 | Deadline order (EDF) serves 5.7 sessions/h per L40S at 90% on time, 1.5x the best prior scheduler (LAS 3.8, CacheWise 3.6) and 3.4x vLLM's default (1.7) (§6.4, goodput figure) | `make c1` | no | 7.5 min |
| C2 | On real vLLM, EDF meets 99.0% of deadlines against 79.2% for CacheWise and 5.2% for FCFS; the simulator predicts all nine policies within 7.3 points (§6.2, Table 9, Figure 6) | `make c2` | no (re-scores the shipped runs) | seconds |
| C3 | Forecast-driven give-up gains up to 7.8 points only with near-perfect forecasts; the real rollout forecaster (sigma 1.77) is 1.8 / 1.4 points below EDF (§7, Figure 7) | `make c3` | no | 1 min |
| C4 | Predictor gates: next tool +5.8% Brier, time left +7.5% CRPS over their baselines (§5.3, Table 4) | `make predictors` | no | ~20 min, 13 GB |
| C5 | Oracle experiments: at load 1.1 with a 1M-token pool, oracle LLF gains 42.91 points over history-based LLF (`analysis/oracle_experiments/FINDINGS.md`) | `make oracle` | no | ~3 min |

Times are on a 20-core machine with the default 8 workers (peak 4.4 GB of RAM), after `make data` (about 2.5 minutes
plus the download). `make quick` runs C1 and C3 on two days in under a minute. `make figures` redraws the report's
scheduling figures in seconds from the results shipped in `results/sweeps/` (the copies in `figures/` are its output),
and `make check` compares a rerun with them row by row: a full rerun of C1 and C3 on this branch matched every row
exactly.

## Getting started (about 15 minutes)

Requirements: Linux or macOS, Python 3.10 or newer, about 16 GB of RAM and 5 GB of disk for the trace. No GPU is
needed except to rerun the real-vLLM experiments.

```bash
git clone TODO-course-repo-url phase_aware_agent && cd phase_aware_agent
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt && pip install -e .
make test                                  # 311 unit tests, under a minute
make c2                                    # claim C2: prints Table 9
make figures                               # the report's scheduling figures into figures/, from results/sweeps
make data && make quick                    # the trace (once), then C1 and C3 on two days, checked against the report
```

The last command prints, for each policy, the share of sessions on time on real vLLM next to the simulator's
prediction; it should match Table 9 of the report exactly.

`make quick` ends with `experiments/compare.py`, which prints each policy's share of sessions on time and
`largest difference 0.00 points (identical)` against the report's results.

`examples/` has four small demos (EDF against FCFS on one trace day, the real-vLLM runs, an animation of the
scheduler's rules, the forecaster's predictions); see `examples/README.md`.

## Data

The FreeInference agentic trace (Harvard MadSys, CC BY 4.0) is downloaded from Hugging Face at a pinned revision:

```bash
python -c "from huggingface_hub import snapshot_download as d; d('harvardMadsys/freeinference_agentic_trace', repo_type='dataset', revision='bb26cf72c9c20f2b05f765d88548156a74d3c253', local_dir='data/freeinference', allow_patterns=['release/*/manifest.json','release/*/traces/*'])"
```

`make data` (`experiments/prepare_data.sh`) downloads it if needed and reduces the 70 day files the experiments use
(history May 17 - Jul 11, test Aug 23 - Sep 1) to the simulator's compact format with `analysis/replay/extract.py`,
about 2.5 minutes and 2.2 GB of RAM after the download. It also unpacks the rollout forecaster's output for the test
days from `results/forecasts/` (24 MB compressed, 96 MB unpacked), which C1 and C3 read.

Splits, all in time order: history tables for the scheduling policies come from May 17 - Jul 11; the scheduling
results replay Aug 23 - Sep 1; the real-vLLM runs replay Aug 16; Sep 2 - 5 is never used. The predictors' splits
are in §5.1 of the report.

## Detailed instructions

### C1: deadline-aware ordering (simulator)

`make c1` (`experiments/c1_ordering.sh`) runs every policy at offered loads 0.3 - 1.3 with and without a CPU tier
on Aug 23 - Sep 1 (L40S step engine, 458K-token KV pool, deadline 4x; 1,080 runs), then the burstiness sweep at load
0.9 (bursts 1 - 16), the sessions per hour of each load and the inter-arrival CV of each burst level, into
`results/rerun/`. `make rerun-figures` draws the figures from it and `make check` compares it with `results/sweeps/`.
Set `WORKERS` to fewer than 8 on machines with less than 16 GB of RAM.

One difference from the shipped results is expected: the report's burstiness sweep covered six policies, the rerun
covers all nine, so the load figure's caption sentence on burstiness reads "at most 4 points" instead of 3 (LAS moves
by 4.0 points and falls just below CacheWise at burst 16).

The same check by hand, about a minute: EDF, FCFS and CacheWise at load 0.9 on the test days, with and without a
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

`make c3` (`experiments/c3_forecast_error.sh`) runs EDF with give-up and backfill at load 0.9, with and without a
CPU tier, fed perfect forecasts, synthetic forecasts with log-scale error sigma 0.3 - 1.6, the rollout forecaster
(the diamonds of Figure 7) and the rollout forecaster recalibrated on Aug 16 - 22, with plain EDF for reference.
Expected gains over EDF (no CPU tier / CPU tier): perfect +7.8 / +1.2, rollout -1.8 / -1.4.

The rollout forecasts are shipped for the test days in `results/forecasts/`; they were produced by
`scripts/her_forecasters_export.py` from the prediction track's tables (P1, P2, P3; §5).

### C4: the predictors

`make predictors` (`experiments/c4_predictors.sh`) builds the request-event and user-turn rows from the trace
(`analysis/dag/`: 2,171,252 request events and 77,955 user turns), then, for each predictor, tunes it on Aug 9 - 15 and
scores it once on the validation week Aug 16 - 22 under the pre-registered rules of `analysis/dag/README.md`.
Expected, as in Table 4:

| Predictor | Picked by tuning | Validation (Aug 16 - 22) |
|---|---|---|
| P1 next tool | chain cat, cat2, cat3, harness, dom; strength 80 | +5.8% Brier (95% CI +5.2, +6.4), pass |
| P2 round duration | chain cat, samecat, prevdur; strength 20 | +4.9% CRPS (95% CI +4.1, +6.1), fail (bar 5%) |
| P3 time left | chain histpath, harness; strength 20 | +7.5% CRPS (95% CI +4.5, +10.0), pass |

The combined forecast (Table 4's last row) gives +5.0% CRPS over the history baseline (95% CI -0.9, +10.2), fail;
P3 alone gives +5.0% (-0.8, +10.2) and adding P1 and P2 changes it by -0.0%, as in §5.3. It peaks at about 12 - 13 GB
of RAM (11.7 GB measured on the tuning week, whose models fit on less data), so the script runs it only when at least
14 GB is free; on a 16 GB machine, close other programs first.

`--validate` reads the validation week once per checkout by design (it leaves a marker under
`data/freeinference/`), so run it from a fresh clone. The model comparison (Tables 5 - 7) is printed by
`python -m prediction.compare.run --leaderboard` from the validated results in `prediction/compare/results/`; each
challenger's `--tune` and `--validate` are described in `prediction/compare/README.md` and
`prediction/compare/ADDITIONAL_BENCHMARK.md`.

### C5: the oracle experiments

`make oracle` (`experiments/c5_oracle.sh`) builds the inputs of `analysis/oracle_experiments/` (the ten days Aug 23 -
Sep 1 as compact files, and the evaluation-day graphs from `prediction.predictor.preprocess_freeinference`), sets up a
workspace with a frozen copy of the simulator (commit a3dbeae) and runs every step of that folder's README, about
2.5 minutes in all. The outputs reproduce `analysis/oracle_experiments/FINDINGS.md`, e.g. at load 1.1 with a 1M-token
pool EDF 91.79%, history-based LLF 49.47% and oracle LLF 92.38% of feasible turns on time. The graph preprocessing
also writes the trace's Sep 2 - 5 split to `data/`; no experiment reads it.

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
