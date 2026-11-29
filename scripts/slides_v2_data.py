"""Data for the slide set v2 that the sweeps do not keep (L40S step engine, 458K pool, deadline 4x, load 0.9):

  cv        the coefficient of variation of session inter-arrival times for each burst level (what "bursty" means)
  cdf       every session's normalized completion time R = (C - a) / (D - a), per policy and memory tier
  series    a real busy window: session arrivals per minute, and per policy the ready queue and how many running
            requests belong to sessions already past their deadline

    PYTHONPATH=. python scripts/slides_v2_data.py {cv,cdf,series} OUT.json
"""

from __future__ import annotations

import json
import statistics
import sys

from analysis.replay.burst_eval import SCHEDULERS, config, find_compress_load
from analysis.replay.run_gate import PROFILES, TRAIN_DAYS, load
from analysis.replay.sim import Cheap, Simulator, arrival_time

GPU = PROFILES["l40s_steps"]
POOL = 457824.0
TRACES = {
    "fi": dict(compact="data/freeinference/compact", train_compact="data/freeinference/compact", train_days=TRAIN_DAYS,
               days=["2026-08-%02d" % d for d in range(23, 32)] + ["2026-09-01"], pred="data/herfc/turn.jsonl",
               policies=["FCFS + LRU (vLLM)", "CacheWise", "SRPT (history estimates)", "EDF + LRU", "My EDF (give-up + backfill)",
                         "My EDF (give-up + backfill), perfect forecasts"]),
    "co": dict(compact="data/copilot/compact", train_compact="data/copilot/train",
               train_days=["2026-06-02", "2026-06-03", "2026-06-04", "2026-06-05"],
               days=["2026-06-02", "2026-06-03", "2026-06-04", "2026-06-05"], pred=None,
               policies=["FCFS + LRU (vLLM)", "CacheWise", "SRPT (history estimates)", "EDF + LRU", "My EDF (give-up + backfill), sigma 1.6",
                         "My EDF (give-up + backfill), perfect forecasts"]),
}
TIERS = ["recompute", "CPU tier 3.2x, shared link"]


def sessions_of(tr, day):
    t = TRACES[tr]
    s = load(t["compact"], day, GPU, reply="fixed:5", unit="session")
    return [x for x in s if max(r.prompt for r in x.reqs) <= POOL]


def pred_table(path):
    by = {}
    for line in open(path):
        r = json.loads(line)
        by.setdefault(r["session"], []).append(((r["turn"], r["step"]), (r["actual"], {float(k): v for k, v in r["q"].items()})))
    return {(sid, i): f for sid, rows in by.items() for i, (_, f) in enumerate(sorted(rows))}


def cfg_for(tr, tier, policy, compress, burst, table):
    task = dict(engine="steps", tier=tier, scheduler=policy, kv=POOL, slots=8, scale=4.0, burst=burst, window=3600.0)
    extra = dict(SCHEDULERS[policy])
    if extra.get("real_forecast"):                 # burst_eval.config reads the table from its globals
        import analysis.replay.burst_eval as be
        be._G["pred_table"] = table
    return config(task, compress)


def cv():
    out = {}
    for tr in TRACES:
        for b in (1, 2, 4, 8, 16):
            cvs = []
            for d in TRACES[tr]["days"]:
                s = sessions_of(tr, d)
                c, _ = find_compress_load(s, GPU, 8, 0.9)
                cfg = cfg_for(tr, TIERS[1], "EDF + LRU", c, float(b), None)
                t = sorted(arrival_time(x.arrival, cfg) for x in s)
                gaps = [y - x for x, y in zip(t, t[1:])]
                cvs.append(statistics.pstdev(gaps) / statistics.mean(gaps))
            out[f"{tr}:{b}"] = statistics.mean(cvs)
            print(tr, b, round(out[f"{tr}:{b}"], 2), flush=True)
    return out


def cdf():
    out = {}
    for tr, t in TRACES.items():
        cheap = Cheap([x for d in t["train_days"] for x in load(t["train_compact"], d, GPU, reply="fixed:5", unit="session")], GPU)
        table = pred_table(t["pred"]) if t["pred"] else None
        for d in t["days"]:
            s = sessions_of(tr, d)
            c, _ = find_compress_load(s, GPU, 8, 0.9)
            for tier in TIERS:
                for p in t["policies"]:
                    sim = Simulator(s, cfg_for(tr, tier, p, c, 1.0, table), cheap).run()
                    out.setdefault(f"{tr}|{tier}|{p}", []).extend(x.latency / x.budget for x in sim.turns)
        print(tr, "done", flush=True)
    return out


def series(tr="fi", day="2026-08-26", tier=TIERS[1], burst=4.0, every=60.0, hours=3.0):
    t = TRACES[tr]
    cheap = Cheap([x for d in t["train_days"] for x in load(t["train_compact"], d, GPU, reply="fixed:5", unit="session")], GPU)
    table = pred_table(t["pred"]) if t["pred"] else None
    s = sessions_of(tr, day)
    c, _ = find_compress_load(s, GPU, 8, 0.9)
    out = {}
    for p in ("EDF + LRU", "My EDF (give-up + backfill), perfect forecasts", "FCFS + LRU (vLLM)"):
        cfg = cfg_for(tr, tier, p, c, burst, table)
        rec, nxt = [], [0.0]

        def snap(sim, now):
            while nxt[0] < now:
                late = sum(1 for r in sim.runs.values() if r.st.deadline < nxt[0])
                rec.append((nxt[0], len(sim.ready) + len(sim.demoted), late, len(sim.runs)))
                nxt[0] += every
        sim = Simulator(s, cfg, cheap)
        sim.recorder = snap
        sim.run()
        out[p] = rec
        arrivals = sorted(arrival_time(x.arrival, cfg) for x in s)
    # the busiest `hours` by arrivals
    span = hours * 3600
    best = max(range(0, int(arrivals[-1] - span), 300), key=lambda a: sum(1 for x in arrivals if a <= x < a + span))
    keep = lambda rows: [r for r in rows if best <= r[0] < best + span]
    per_min = [sum(1 for x in arrivals if a <= x < a + every) for a in range(best, int(best + span), int(every))]
    return {"start": best, "every": every, "arrivals": per_min, "policies": {p: keep(v) for p, v in out.items()},
            "trace": tr, "day": day, "tier": tier, "burst": burst}


if __name__ == "__main__":
    what, path = sys.argv[1], sys.argv[2]
    data = {"cv": cv, "cdf": cdf, "series": series}[what]()
    json.dump(data, open(path, "w"))
    print("written", path)
