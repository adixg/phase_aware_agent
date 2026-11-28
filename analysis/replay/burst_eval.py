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
import json
import math
import multiprocessing as mp
from collections import Counter, defaultdict

import numpy as np

from analysis.replay.run_gate import PROFILES, TRAIN_DAYS, find_compress, load
from analysis.replay.sim import Cheap, Config, Simulator, arrival_time, summarize
from analysis.replay.slo_scale import TARGETS, min_scale

L40S, OFFLOAD = PROFILES["l40s"], PROFILES["l40s_offload"]
TIERS = {   # name: (profile, cpu_tokens as a multiple of the GPU pool, shared link)
    "recompute": (L40S, None, False),
    "CPU tier 3.2x, shared link": (OFFLOAD, 3.2, True),
    "CPU tier 1x, shared link": (OFFLOAD, 1.0, True),
}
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
_G: dict = {}


def find_compress_peak(sessions, slots: int, target: float, window: float = 3600.0) -> tuple[float, float]:
    """Compression at which the busiest window's GPU work (by session start) is `target` of the slots'
    capacity: the server is sized for its peak hour, as services are, rather than for the day's mean.
    Returns (compress, horizon), as run_gate.find_compress does."""
    t0 = np.array([s.arrival for s in sessions])
    work = np.array([sum(r.ideal for r in s.reqs) for s in sessions])

    def peak(c: float) -> float:
        k = np.floor(t0 / c / window).astype(int)
        return np.bincount(k, weights=work).max() / (slots * window)

    lo, hi = 1e-4, 1e4
    for _ in range(60):                      # peak(c) grows with c, though not smoothly: bisect in log space
        mid = math.sqrt(lo * hi)
        lo, hi = (mid, hi) if peak(mid) < target else (lo, mid)
    c = max((x for x in np.geomspace(lo, 2 * lo, 400) if peak(x) <= target), default=lo)   # window edges move
    return c, (t0.max() - t0.min()) / c


def config(task: dict, compress: float) -> Config:
    profile, mult, link = TIERS[task["tier"]]
    extra = dict(SCHEDULERS[task["scheduler"]])
    if mult is not None:
        extra.update(cpu_tokens=mult * task["kv"], shared_link=link)
    return Config(task["slots"], task["kv"], profile, deadline_mode="proportional", slack=task["scale"],
                  compress=compress, burst=task["burst"], burst_window_s=task["window"], shared_prefill=True, **extra)


def run_one(task: dict) -> dict:
    sessions, compress, horizon = _G[(task["day"], task["load"])]
    return {**task, **summarize(Simulator(sessions, config(task, compress), _G["cheap"]).run(), horizon)}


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
    ap.add_argument("--train-compact", default=None, help="sessions for the history tables (default: --compact)")
    ap.add_argument("--train-days", default=None, help="their days, comma separated (default: run_gate.TRAIN_DAYS)")
    ap.add_argument("--min-gpu-share", type=float, default=0.0,
                    help="keep only sessions whose GPU work is at least this share of their time alone")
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
    train = [s for d in train_days for s in load(args.train_compact or args.compact, d, L40S, reply="fixed:5", unit="session")]
    _G["cheap"] = Cheap(train, L40S)
    del train
    for day in days:
        sessions = [s for s in load(args.compact, day, L40S, reply="fixed:5", unit="session")
                    if sum(r.ideal for r in s.reqs) >= args.min_gpu_share * s.z[0]]
        if len(sessions) < 2:
            print(f"{day}: fewer than 2 sessions kept, skipped", flush=True)
            continue
        for ld in loads:
            fc = find_compress_peak if args.load_basis == "peak" else find_compress
            _G[(day, ld)] = (sessions, *fc(sessions, args.slots, ld))
            compress = _G[(day, ld)][1]
            print(f"{day} load {ld}: {len(sessions):,} sessions, starts per minute over the mean (p95 / peak): "
                  + ", ".join("burst {:g} {:.1f}/{:.1f}".format(b, *burstiness(sessions, compress, b, args.window))
                              for b in bursts), flush=True)
    days = [d for d in days if any(k[0] == d for k in _G if isinstance(k, tuple))]
    tasks = [dict(day=d, load=ld, load_basis=args.load_basis, burst=b, window=args.window, scale=s, kv=k, tier=t, scheduler=n, slots=args.slots)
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
