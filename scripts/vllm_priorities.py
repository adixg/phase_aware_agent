"""Per-request priorities that make real vLLM's priority scheduler (--scheduling-policy priority: lower runs first)
follow each policy of the results slides, for a pressure-replay workload. Run on the laptop (it needs the trace's
training days and the forecasts); the output is a small JSON committed next to the workload, read by
pressure_replay.py replay --policy NAME.

    PYTHONPATH=. python scripts/vllm_priorities.py workloads/pressure_2026-08-16.json

Every time is in the workload's (scaled, replay) seconds, on the fitted L40S profile at a busy batch of 8, as the
deadlines are: deadline = arrival + 4 x the session's time alone.

  fcfs        none (vLLM's default order)
  edf         the session's deadline
  srpt        estimated remaining time (the simulator's history tables, from scaled training days)
  lst         deadline - estimated remaining time (least slack)
  las         GPU time the session has used before this request (Autellix's program-level least attained service)
  continuum   the session's arrival (program-level FCFS; its KV time-to-live pins are not reproducible in vLLM)
  cachewise   tokens the request adds to the cache (its reuse-aware eviction is not reproducible in vLLM)
  myedf       the deadline, but sent to the back when the rollout forecaster (P1 + P2 + P3) gives the turn under a
              1% chance to finish by its deadline: checked at send time from the forecast's remaining time
  myedf_oracle  the same with the true remaining time
(Backfill, part of Your EDF in the simulator, is not reproducible: vLLM decides what fits.)
"""

from __future__ import annotations

import glob
import json
import os
import sys

from analysis.replay.run_gate import PROFILES
from analysis.replay.sim import POLICIES, Cheap, build_sessions, call_time, estimate_remaining
from analysis.replay.validate_pressure import sessions_of

PROFILE = PROFILES["l40s_steps"]
SCALE, MAX_REQ, MAX_OUT, MAX_GAP, MAX_LEN, REPLY = 16.0, 30, 1024, 60.0, 32768, 5.0
DEADLINE_SCALE = 4.0
TRAIN_DAYS = ["2026-07-%02d" % d for d in range(26, 32)] + ["2026-08-%02d" % d for d in range(1, 9)]


def scaled_day(day: str) -> list[dict]:
    """A trace day as pressure_replay.py prepare scales it (tokens and times / 16), in sessions_of's format."""
    raw = []
    for f in sorted(glob.glob(f"data/freeinference/compact/*__{day}.json")):
        raw += json.load(open(f))["sessions"]
    out = []
    for s in raw:
        reqs = s["requests"][:MAX_REQ]
        if len(reqs) < 3:
            continue
        rows, prev = [], 0
        for i, r in enumerate(reqs):
            prompt = max(16, round(r["prompt"] / SCALE))
            lcp = 0 if i == 0 else min(round(r["lcp"] / SCALE), prev, prompt)
            nxt = reqs[i + 1] if i + 1 < len(reqs) else None
            gap = None if nxt is None else (REPLY if nxt["user"] else min(r["gap"] / 1000, MAX_GAP)) / SCALE
            rows.append({"prompt": prompt, "lcp": lcp, "completion": max(1, min(round(r["completion"] / SCALE), MAX_OUT)),
                         "append": False, "user": bool(r["user"]) or i == 0,
                         "cat": "__none__" if nxt is None or nxt["user"] else "Read",
                         "gap": None if gap is None else 1000 * gap})
            prev = prompt
        if max(x["prompt"] for x in rows) <= MAX_LEN - MAX_OUT:
            out.append({"sid": s["sid"], "start": 0.0, "requests": rows})
    return out


def main():
    path = sys.argv[1]
    work = json.load(open(path))
    train = build_sessions([s for d in TRAIN_DAYS for s in scaled_day(d)], PROFILE, unit="session")
    cheap = Cheap(train, PROFILE)
    sessions = build_sessions(sessions_of(work, 1.0), PROFILE, unit="session")
    by_sid = {s["sid"]: s for s in work["sessions"]}

    rollout = {}                                         # (sid, index) -> (actual, P(finish) 1% quantile), trace units
    for line in open("data/herfc/rollout.jsonl"):
        r = json.loads(line)
        rollout.setdefault(r["session"], []).append(((r["turn"], r["step"]), (r["actual"], r["q"]["0.01"])))
    rollout = {sid: [v for _, v in sorted(rows)] for sid, rows in rollout.items()}

    pri = {k: {} for k in ("edf", "srpt", "lst", "las", "continuum", "cachewise", "myedf", "myedf_oracle")}
    est = {"myedf": {}, "myedf_oracle": {}}
    missing = 0
    for s in sessions:
        w = by_sid[s.sid]
        calls = [call_time(PROFILE, r["prompt"] - (r["lcp"] if i else 0), r["prompt"], r["completion"])
                 for i, r in enumerate(w["requests"])]
        gaps = [r["gap_after_s"] or 0.0 for r in w["requests"]]
        deadline = w["arrival_s"] + DEADLINE_SCALE * (sum(calls) + sum(gaps))
        n = len(calls)
        truth = [sum(calls[i:]) + sum(gaps[i:n - 1]) for i in range(n)]     # remaining time alone, this request on
        hist = [estimate_remaining(r, POLICIES["srpt_cheap"], cheap, PROFILE) for r in s.reqs]
        fc = rollout.get(s.sid, [])
        ms = lambda x: int(round(1000 * x))
        pri["edf"][s.sid] = [ms(deadline)] * n
        pri["srpt"][s.sid] = [ms(h) for h in hist]
        pri["lst"][s.sid] = [ms(deadline - h) for h in hist]
        pri["las"][s.sid] = [ms(sum(calls[:i])) for i in range(n)]
        pri["continuum"][s.sid] = [ms(w["arrival_s"])] * n
        pri["cachewise"][s.sid] = [r["prompt"] - (r["lcp"] if i else 0) + r["completion"] for i, r in enumerate(w["requests"])]
        pri["myedf"][s.sid] = pri["myedf_oracle"][s.sid] = [ms(deadline)] * n
        est["myedf_oracle"][s.sid] = truth
        e = []
        for i in range(n):                                # the forecast's error ratio applied to the true time, as in the
            if i < len(fc) and fc[i][0] and fc[i][0] > 0:   # simulator; no forecast: never give up
                e.append(truth[i] * max(0.0, fc[i][1]) / fc[i][0])
            else:
                e.append(0.0)
                missing += 1
        est["myedf"][s.sid] = e
    out = path[:-len(".json")] + ".priorities.json"
    meta = {"workload": os.path.basename(path), "deadline_scale": DEADLINE_SCALE, "profile": "l40s_steps (ref_batch 8)",
            "history_days": [TRAIN_DAYS[0], TRAIN_DAYS[-1]], "forecaster": "rollout (data/herfc/rollout.jsonl), P(finish) 1%",
            "requests_without_forecast": missing,
            "units": "priorities: ms (cachewise: tokens); give-up estimates: seconds; lower priority runs first"}
    json.dump({"meta": meta, "priority": pri, "giveup_remaining_s": est}, open(out, "w"))
    print(out, json.dumps(meta))


if __name__ == "__main__":
    main()
