"""Bursty arrivals with looser deadlines: how much deadline scale does each scheduler need as arrivals bunch up?
Same sessions, load and pool for every row; only the arrival pattern (Config.burst: each window's session starts
squeezed into its first 1/burst) and the deadline scale change. The answer per scheduler is the smallest scale at
which 95% (99%) of sessions finish on time, pooled over the days, at each burst level.

    python -m analysis.replay.burst_eval --days 2026-07-15 --out burst.jsonl          # the grid
    python -m analysis.replay.burst_eval --report burst.jsonl                          # the table
    python -m analysis.replay.burst_eval --compact data/copilot/compact --train-compact data/copilot/train \
        --train-days 2026-06-02 --days 2026-06-02 --load-basis peak --loads 0.95 --out copilot.jsonl

--load-basis peak sizes the server for the day's busiest hour (--loads is that hour's load) rather than its mean:
real days have hours at 1.5-2x the mean, which a mean-sized server cannot keep up with whatever it does. With a
1-hour --window, bursts then only move starts within each hour, so the peak-hour load stays as set.
--min-gpu-share keeps the sessions whose GPU work is at least that share of their time alone.

The first lines printed measure how bursty the arrivals are: session starts per minute (simulated time), the
95th percentile and the peak over the mean. burst 1 is the trace's own pattern, so the other rows can be read
as "x times burstier than recorded". Memory: one day's sessions per worker, a few hundred MB.
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import math
import multiprocessing as mp
from collections import Counter, defaultdict

import numpy as np

from analysis.replay.run_gate import PROFILES, TRAIN_DAYS, load
from analysis.replay.sim import Cheap, Config, Simulator, arrival_time, summarize
from analysis.replay.slo_scale import TARGETS, min_scale

L40S, OFFLOAD = PROFILES["l40s"], PROFILES["l40s_offload"]
ENGINES = {"slots": ("l40s", "l40s_offload"), "steps": ("l40s_steps", "l40s_steps_offload"),
           "h200_slots": ("h200", "h200_offload"), "h200_steps": ("h200_steps", "h200_steps_offload")}


def tiers(engine: str) -> dict:
    """name: (profile, cpu_tokens as a multiple of the GPU pool, shared link)"""
    gpu, cpu = (PROFILES[n] for n in ENGINES[engine])
    slow = dataclasses.replace(cpu, reload_ms=10 * cpu.reload_ms)
    return {"recompute": (gpu, None, False), "CPU tier 3.2x, shared link": (cpu, 3.2, True),
            "CPU tier 1x, shared link": (cpu, 1.0, True), "CPU tier 3.2x, link 10x slower": (slow, 3.2, True)}


TIERS = tiers("slots")
SCHEDULERS = {
    "FCFS + LRU (vLLM)": dict(policy="fcfs"),
    "EDF + LRU": dict(policy="edf"),
    "Continuum (TTL pins)": dict(policy="continuum", pin="ttl"),
    "CacheWise": dict(policy="fewest", eviction="cachewise"),
    "EDF + TTL pins": dict(policy="edf", pin="ttl"),
    "oracle SRPT": dict(policy="srpt_oracle"),        # knows the future for the order only: LRU eviction
    # the future for memory too: evict the prefix needed furthest ahead, preempt lower-ranked running requests
    "EDF + oracle eviction": dict(policy="edf", eviction="oracle"),
    "EDF + preemption": dict(policy="edf", preempt="priority"),
    "oracle SRPT + oracle eviction": dict(policy="srpt_oracle", eviction="oracle"),
    "oracle LLF + oracle eviction": dict(policy="llf_oracle", eviction="oracle"),
    "oracle LLF + oracle evict + preempt": dict(policy="llf_oracle", eviction="oracle", preempt="priority"),
}
DEFAULT_SCHEDULERS = list(SCHEDULERS)[:6]
SCHEDULERS["SRPT (history estimates)"] = dict(policy="srpt_cheap")    # shortest remaining time, from history tables
SCHEDULERS["LLF (history estimates)"] = dict(policy="llf_cheap")   # least slack: deadline - remaining (history tables)
SCHEDULERS["LLF (true remaining)"] = dict(policy="llf_oracle")    # least slack with the true remaining time
SCHEDULERS["LAS (Autellix-style)"] = dict(policy="las")           # least GPU time attained by the session so far
SCHEDULERS["EDF + history eviction"] = dict(policy="edf", eviction="cheap")   # evict by history-estimated tool time left
SCHEDULERS["EDF + size-aware eviction, perfect tool times"] = dict(policy="edf", eviction="size_oracle")
SCHEDULERS["EDF + size-aware eviction, history"] = dict(policy="edf", eviction="size_cheap")
SCHEDULERS["EDF + deadline-ordered prefill"] = dict(policy="edf", prefill_order="deadline")
SCHEDULERS["EDF + deadline prefill + size-aware eviction (perfect)"] = dict(policy="edf", eviction="size_oracle", prefill_order="deadline")
SCHEDULERS["EDF + deadline prefill + size-aware eviction (history)"] = dict(policy="edf", eviction="size_cheap", prefill_order="deadline")
SCHEDULERS["EDF + backfill"] = dict(policy="edf", backfill=True)
# "Your EDF": EDF + give-up (P(finish) < 1%) + backfill; with Mallika's forecaster (--pred-table), with forecasts at its
# measured error (sigma 1.6, for traces without the forecaster), or with perfect forecasts
SCHEDULERS["My EDF (give-up + backfill)"] = dict(policy="edf_giveup_pred", real_forecast=True, pred_quantile=0.01, backfill=True)
for _k, _f in (("2%", 0.51), ("1%", 0.265), ("0.5%", 0.14)):   # factors fitted on Aug 16-22: wrongful give-ups -> _k
    SCHEDULERS[f"My EDF (give-up + backfill), recalibrated {_k}"] = dict(policy="edf_giveup_pred", real_forecast=True,
                                                                      pred_quantile=0.01, pred_shrink=_f, backfill=True)
SCHEDULERS["My EDF (give-up + backfill), sigma 1.6"] = dict(policy="edf_giveup_pred", pred_error=1.6, pred_quantile=0.01, backfill=True)
SCHEDULERS["My EDF (give-up + backfill), perfect forecasts"] = dict(policy="edf_giveup_oracle", backfill=True)
for _err in (0.3, 0.6, 1.0):   # the sigma sweep for "Your EDF" (1.6 is above)
    SCHEDULERS[f"My EDF (give-up + backfill), sigma {_err:g}"] = dict(policy="edf_giveup_pred", pred_error=_err, pred_quantile=0.01, backfill=True)    # a later call that fits runs while the first waits
# EDF + early give-up: EDF's order, but a turn whose remaining time can no longer fit its deadline waits behind
# the rest. Oracle: the true remaining time; predicted: the median sample, or the 1/8 quantile (optimistic: gives up
# only when even a low forecast misses).
SCHEDULERS["EDF + oracle give-up"] = dict(policy="edf_giveup_oracle")
for _err in (0.3, 0.6, 1.0, 1.6):    # the same rule as the real forecasters' tuned one: give up below P(finish) 0.01
    SCHEDULERS[f"EDF + give-up, error {_err:g}, p 0.01"] = dict(policy="edf_giveup_pred", pred_error=_err, pred_quantile=0.01)
for _err in (0.3, 1.0):
    for _q, _qn in ((0.5, "median"), (0.125, "optimistic")):
        SCHEDULERS[f"EDF + give-up, error {_err:g}, {_qn}"] = dict(policy="edf_giveup_pred", pred_error=_err, pred_quantile=_q)
# variants: the lowest sample; act only on forecasts stating sigma <= 0.6 ("gated"); give up only within 60 s of
# the pool being short of memory ("under pressure")
SCHEDULERS["EDF + oracle give-up, under pressure"] = dict(policy="edf_giveup_oracle", giveup_pressure_s=60.0)
for _err in (0.3, 1.0):
    _base = dict(policy="edf_giveup_pred", pred_error=_err, pred_quantile=0.125)
    SCHEDULERS[f"EDF + give-up, error {_err:g}, lowest"] = dict(_base, pred_quantile=0.0)
    SCHEDULERS[f"EDF + give-up, error {_err:g}, optimistic, gated"] = dict(_base, giveup_gate=0.6)
    SCHEDULERS[f"EDF + give-up, error {_err:g}, optimistic, under pressure"] = dict(_base, giveup_pressure_s=60.0)
    SCHEDULERS[f"EDF + give-up, error {_err:g}, optimistic, gated, under pressure"] = dict(_base, giveup_gate=0.6, giveup_pressure_s=60.0)
# The real turn forecaster (scripts/turn_forecast_export.py, --pred-table): its p10/p50/p90 of the turn's time left,
# as median / optimistic (1/8 quantile) / lowest (1/20) on a lognormal through them; gate: stated sigma <= 1.5 (the
# forecaster never states less than about 1.3). The stand-in at its measured sigma (1.6) for comparison.
for _q, _qn in ((0.5, "median"), (0.125, "optimistic"), (0.05, "lowest")):
    SCHEDULERS[f"EDF + give-up, real forecast, {_qn}"] = dict(policy="edf_giveup_pred", real_forecast=True, pred_quantile=_q)
    SCHEDULERS[f"EDF + give-up, real forecast, {_qn}, gated"] = dict(policy="edf_giveup_pred", real_forecast=True,
                                                                     pred_quantile=_q, giveup_gate=1.5)
    SCHEDULERS[f"EDF + give-up, error 1.6, {_qn}"] = dict(policy="edf_giveup_pred", pred_error=1.6, pred_quantile=_q)
# Any forecast table (--pred-table): give up on a turn when the forecast's probability of finishing in time is below p
for _p in (0.01, 0.02, 0.05, 0.1, 0.2, 0.3, 0.5):
    SCHEDULERS[f"EDF + give-up, forecast, p {_p:g}"] = dict(policy="edf_giveup_pred", real_forecast=True, pred_quantile=_p)
# SRPT on a predictor's remaining time (the turn's remaining compute + tool gaps): the truth x a per-session
# lognormal bias (sigma = error x lognormal(0, 0.5)), the median of 8 samples. Error 0 is oracle SRPT's order.
for _err in (0.0, 0.3, 0.6, 1.0):
    SCHEDULERS[f"SRPT, predicted, error {_err:g}"] = dict(policy="srpt_pred", pred_error=_err)
    for _tie in (60, 300):      # EDF, near-tied deadlines (same _tie-second bucket) shortest predicted first
        SCHEDULERS[f"EDF + SRPT ties {_tie}s, error {_err:g}"] = dict(policy="edf_srpt_pred", pred_error=_err, tie_s=_tie)
# The rollout planner (analysis/replay/planner.py) over EDF: at each free slot it scores EDF's best 3 by 120 s
# rollouts under 8 sampled futures (the true future with lognormal `error`, refreshed every 3 user turns);
# memory: also charge what each choice would evict; confidence: override EDF only if it wins in that share.
PLANNERS = {
    "planner, exact forecast": dict(error=0.0, memory=False),
    "planner, exact forecast, memory-aware": dict(error=0.0, memory=True),
    "planner, error 0.3, memory-aware": dict(error=0.3, memory=True),
    "planner, error 1, memory-aware": dict(error=1.0, memory=True),
    "planner, error 1, memory-aware, confidence 0.75": dict(error=1.0, memory=True, confidence=0.75),
}
for _name in PLANNERS:
    SCHEDULERS[_name] = dict(policy="edf")
# Predictive offload and prefetch (needs a CPU tier): when a call ends and the coming tool gap is predicted to
# last 10 s or more, the cache leaves the GPU and is copied back just before the predicted return. Each gap's
# error sigma is `error` x lognormal(0, 0.5); with a gate, only predictions stating a sigma under it are used.
PREFETCH = dict(policy="edf", offload_after_s=10.0, gap_spread=0.5)
SCHEDULERS["EDF + prefetch, exact tool times"] = dict(PREFETCH)
for _err in (0.5, 1.0, 1.5, 2.0):
    SCHEDULERS[f"EDF + prefetch, error {_err:g}"] = dict(PREFETCH, gap_error=_err)
    for _gate in (0.5, 1.0):
        if _gate < _err * 2:
            SCHEDULERS[f"EDF + prefetch, error {_err:g}, gate {_gate:g}"] = dict(PREFETCH, gap_error=_err, gap_gate=_gate)
_G: dict = {}


def gpu_seconds(s, profile, slots: int) -> float:
    """A session's share of the server's time when it runs full. Slot engine: its time alone over the slots.
    Step engine: each prompt token's cost (with its attention, in mixed steps), and each output token's share of a full batch's step (the step's
    fixed cost split over `slots` decoders, plus its own per-request and KV-read cost)."""
    if profile.step_ms is None:
        return sum(r.ideal for r in s.reqs) / slots
    p, ms = profile, 0.0
    for r in s.reqs:
        new, n = r.prompt - r.base, max(0, r.completion - 1)
        prompt = p.step_prefill_ms * new + p.step_attn_ms * new * (r.prompt - new / 2) / 1e6
        ms += p.overhead_ms / slots + prompt * p.step_mix + p.step_ms * new / p.step_tokens   # beside decoders: mixed steps
        ms += n * (p.step_ms / slots + p.step_seq_ms) + p.step_kv_ms * n * (r.prompt + n / 2) / 1000
    return ms / 1000


def find_compress_load(sessions, profile, slots: int, target: float) -> tuple[float, float]:
    """Compression at which the day's GPU work is `target` of the server's time (run_gate.find_compress,
    with the work measured on the engine in use)."""
    work = sum(gpu_seconds(s, profile, slots) for s in sessions)
    horizon = work / target
    span = max(s.arrival for s in sessions) - min(s.arrival for s in sessions)
    return span / horizon, horizon


def find_compress_peak(sessions, profile, slots: int, target: float, window: float = 3600.0) -> tuple[float, float]:
    """Compression at which the busiest window's GPU work is `target` of the server's capacity: the server is
    sized for its peak hour, as services are, rather than for the day's mean. A session's work is spread over
    the time it runs (its start to start + time alone, which compression leaves alone), so one long session
    counts towards every hour it spans. Returns (compress, horizon), as run_gate.find_compress does."""
    t0 = np.array([s.arrival for s in sessions])
    dur = np.array([max(1e-9, sum(s.z)) for s in sessions])
    work = np.array([gpu_seconds(s, profile, slots) for s in sessions])

    def peak(c: float) -> float:
        a = t0 / c
        b = a + dur
        n = int(math.ceil(b.max() / window)) + 1
        load = np.zeros(n)
        for lo_, hi_, w, d in zip(a, b, work, dur):
            k0, k1 = int(lo_ // window), int(hi_ // window)
            if k0 == k1:
                load[k0] += w
                continue
            ks = np.arange(k0, k1 + 1)
            overlap = np.minimum(hi_, (ks + 1) * window) - np.maximum(lo_, ks * window)
            load[ks] += w * overlap / d
        return load.max() / window

    lo, hi = 1e-4, 1e4
    for _ in range(50):                      # peak(c) grows with c, though not smoothly: bisect in log space
        mid = math.sqrt(lo * hi)
        lo, hi = (mid, hi) if peak(mid) < target else (lo, mid)
    c = max((x for x in np.geomspace(lo, 1.2 * lo, 60) if peak(x) <= target), default=lo)   # window edges move
    if peak(c) > target:
        raise ValueError(f"no compression gets the busiest hour under {target}: the work alive at once exceeds it")
    return c, (t0.max() - t0.min()) / c


def config(task: dict, compress: float) -> Config:
    profile, mult, link = tiers(task.get("engine", "slots"))[task["tier"]]
    extra = dict(SCHEDULERS[task["scheduler"]])
    if extra.pop("real_forecast", False):
        if "pred_table" not in _G:
            raise SystemExit("this scheduler needs --pred-table")
        extra["pred_table"] = _G["pred_table"]
    if mult is not None:
        extra.update(cpu_tokens=mult * task["kv"], shared_link=link)
    return Config(task["slots"], task["kv"], profile, deadline_mode="proportional", slack=task["scale"],
                  compress=compress, burst=task["burst"], burst_window_s=task["window"],
                  shared_prefill=profile.step_ms is None, **extra)     # the step engine models prefill itself


def run_one(task: dict) -> dict:
    sessions, compress, horizon = _G[(task["day"], task["load"])]
    planner = None
    if task["scheduler"] in PLANNERS:
        from analysis.replay.planner import NoisyOracle, RolloutPlanner
        kw = PLANNERS[task["scheduler"]]
        planner = RolloutPlanner(NoisyOracle(error=kw["error"], samples=8), refresh_turns=3, candidates=3,
                                 horizon=120.0, samples=8, confidence=kw.get("confidence", 0.0), memory=kw["memory"])
    sim = Simulator(sessions, config(task, compress), _G["cheap"], planner=planner).run()
    out = {**task, **summarize(sim, horizon)}
    if planner is not None:
        out.update(decisions=planner.decisions, changed=planner.changed)
    return out


def burstiness(sessions, compress: float, burst: float, window: float) -> tuple[float, float]:
    """Session starts per simulated minute: (95th percentile, peak) over the mean, empty minutes included."""
    cfg = Config(1, 1.0, L40S, compress=compress, burst=burst, burst_window_s=window)
    per_min = Counter(int(arrival_time(s.arrival, cfg) // 60) for s in sessions)
    counts = np.array([per_min.get(m, 0) for m in range(max(per_min) + 1)], dtype=float)
    return float(np.percentile(counts, 95) / counts.mean()), float(counts.max() / counts.mean())


def report(path: str) -> None:
    rows = [json.loads(line) for line in open(path)]
    curves: dict = defaultdict(lambda: defaultdict(lambda: [0.0, 0]))   # key -> scale -> [on time, feasible]
    for r in rows:
        if r["attainment"] is None:
            continue
        c = curves[(r["load"], r["kv"], r["tier"], r["burst"], r["scheduler"])][r["scale"]]
        c[0] += r["attainment"] * r["feasible_turns"]
        c[1] += r["feasible_turns"]
    bursts = sorted({k[3] for k in curves})
    for load, kv, tier in sorted({k[:3] for k in curves}):
        for target in TARGETS:
            print(f"\nload {load}, pool {kv:,.0f} tokens, {tier}: smallest deadline scale for {target:.0%} on time"
                  " (- = not reached on the grid)")
            print(f"  {'scheduler':36s}" + "".join(f"  burst {b:<4g}" for b in bursts))
            for name in [n for n in SCHEDULERS if any(k[4] == n for k in curves)]:
                cells = []
                for b in bursts:
                    pts = curves.get((load, kv, tier, b, name))
                    s = min_scale({k: v[0] / v[1] for k, v in pts.items() if v[1]}, target) if pts else None
                    cells.append(f"  {s:10.2f}" if s is not None else f"  {'-':>10s}")
                print(f"  {name:36s}" + "".join(cells))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--compact", default="data/freeinference/compact")
    ap.add_argument("--days", default="2026-07-15,2026-07-18,2026-07-22,2026-07-25,2026-07-29,2026-08-01,2026-08-05")
    ap.add_argument("--bursts", default="1,2,4,8")
    ap.add_argument("--window", type=float, default=600.0, help="burst window, simulated seconds")
    ap.add_argument("--scales", default="1.5,2,3,5,8,12")
    ap.add_argument("--loads", default="0.7")
    ap.add_argument("--load-basis", default="mean", choices=["mean", "peak"],
                    help="mean: the day's average load is --loads; peak: its busiest hour's is (the server is sized for it)")
    ap.add_argument("--kv", default="2000000,1000000")
    ap.add_argument("--tiers", default=";".join(TIERS), help="separated by ;")
    ap.add_argument("--schedulers", default=";".join(DEFAULT_SCHEDULERS), help="separated by ;")
    ap.add_argument("--slots", type=int, default=8)
    ap.add_argument("--engine", default="slots", choices=list(ENGINES),
                    help="slots: each request holds a slot for a fixed time; steps: vLLM-style shared steps")
    ap.add_argument("--train-compact", default=None, help="sessions for the history tables (default: --compact)")
    ap.add_argument("--train-days", default=None, help="their days, comma separated (default: run_gate.TRAIN_DAYS)")
    ap.add_argument("--max-prompt", type=float, default=None,
                    help="drop sessions with any prompt over this many tokens (e.g. the KV pool: a real GPU cannot hold them)")
    ap.add_argument("--min-gpu-share", type=float, default=0.0,
                    help="keep only sessions whose GPU work is at least this share of their time alone")
    ap.add_argument("--pred-table", default=None, help="real turn forecasts (scripts/turn_forecast_export.py output)")
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--out")
    ap.add_argument("--report", metavar="JSONL", help="print the table from a finished grid and stop")
    args = ap.parse_args()
    if args.report:
        return report(args.report)
    if not args.out:
        ap.error("--out is required to run the grid")

    days, loads = args.days.split(","), [float(x) for x in args.loads.split(",")]
    bursts = [float(x) for x in args.bursts.split(",")]
    train_days = args.train_days.split(",") if args.train_days else TRAIN_DAYS
    gpu = PROFILES[ENGINES[args.engine][0]]     # sessions' time alone (so deadlines) on the same engine
    train = [s for d in train_days for s in load(args.train_compact or args.compact, d, gpu, reply="fixed:5", unit="session")]
    _G["cheap"] = Cheap(train, gpu)
    if args.pred_table:                  # (session, request index) -> (actual, p10, p50, p90), in each session's order
        by = defaultdict(list)
        with open(args.pred_table) as fh:
            for line in fh:
                r = json.loads(line)
                f = (r["actual"], {float(k): v for k, v in r["q"].items()}) if "q" in r else \
                    (r["actual"], r["p10"], r["p50"], r["p90"])
                by[r["session"]].append(((r["turn"], r["step"]), f))
        _G["pred_table"] = {(sid, i): f for sid, rows in by.items() for i, (_, f) in enumerate(sorted(rows))}
    del train
    for day in days:
        every = load(args.compact, day, gpu, reply="fixed:5", unit="session")
        sessions = [s for s in every if sum(r.ideal for r in s.reqs) >= args.min_gpu_share * s.z[0]
                    and (args.max_prompt is None or max(r.prompt for r in s.reqs) <= args.max_prompt)]
        if args.max_prompt is not None:
            print(f"{day}: kept {len(sessions)} of {len(every)} sessions (prompts up to {args.max_prompt:,.0f} tokens)", flush=True)
        if len(sessions) < 2:
            print(f"{day}: fewer than 2 sessions kept, skipped", flush=True)
            continue
        for ld in loads:
            fc = find_compress_peak if args.load_basis == "peak" else find_compress_load
            _G[(day, ld)] = (sessions, *fc(sessions, gpu, args.slots, ld))
            compress = _G[(day, ld)][1]
            print(f"{day} load {ld}: {len(sessions):,} sessions, starts per minute over the mean (p95 / peak): "
                  + ", ".join("burst {:g} {:.1f}/{:.1f}".format(b, *burstiness(sessions, compress, b, args.window))
                              for b in bursts), flush=True)
    days = [d for d in days if any(k[0] == d for k in _G if isinstance(k, tuple))]
    tasks = [dict(day=d, engine=args.engine, load=ld, load_basis=args.load_basis, burst=b, window=args.window, scale=s, kv=k, tier=t, scheduler=n, slots=args.slots)
             for d in days for ld in loads for b in bursts for s in map(float, args.scales.split(","))
             for k in map(float, args.kv.split(",")) for t in args.tiers.split(";") for n in args.schedulers.split(";")]
    print(len(tasks), "runs", flush=True)
    with mp.get_context("fork").Pool(args.workers, maxtasksperchild=20) as pool, open(args.out, "w") as f:
        for i, row in enumerate(pool.imap_unordered(run_one, tasks, chunksize=1), 1):
            f.write(json.dumps(row) + "\n")
            f.flush()
            if i % 50 == 0 or i == len(tasks):
                print(f"  {i}/{len(tasks)}", flush=True)
    report(args.out)


if __name__ == "__main__":
    main()
