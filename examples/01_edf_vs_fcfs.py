"""Example 1: deadline order against vLLM's first-come order and CacheWise, on one real trace day.

Replays the FreeInference sessions of Aug 26 on the simulated L40S (vLLM-validated step engine, its real 458K-token
KV pool, 8 requests at once) at offered load 0.9, with and without a CPU tier for KV offloading, and prints the share
of sessions that finish by their deadline (arrival + 4 x the session's own time). Each number is one cell of claim C1,
so it also appears in results/sweeps/ (printed alongside). About a minute; needs `make data` first.

    python examples/01_edf_vs_fcfs.py
"""
import json
from pathlib import Path

from analysis.replay.burst_eval import config, find_compress_load
from analysis.replay.run_gate import PROFILES, TRAIN_DAYS, load
from analysis.replay.sim import Cheap, Simulator, summarize

DAY, LOAD, POOL = "2026-08-26", 0.9, 457824.0
POLICIES = ["FCFS + LRU (vLLM)", "CacheWise", "EDF + LRU"]
TIERS = {"CPU tier 3.2x, shared link": "with a CPU tier", "recompute": "no CPU tier"}

gpu = PROFILES["l40s_steps"]
print("building the history tables (May 17 - Jul 11) ...")
cheap = Cheap([s for d in TRAIN_DAYS for s in load("data/freeinference/compact", d, gpu, reply="fixed:5", unit="session")], gpu)
sessions = [s for s in load("data/freeinference/compact", DAY, gpu, reply="fixed:5", unit="session")
            if max(r.prompt for r in s.reqs) <= POOL]                 # larger prompts cannot run on this GPU
compress, horizon = find_compress_load(sessions, gpu, 8, LOAD)       # arrivals squeezed to offered load 0.9
print(f"{DAY}: {len(sessions)} sessions at offered load {LOAD}\n")

shipped = {}
for line in open("results/sweeps/fi_load.jsonl"):
    r = json.loads(line)
    shipped[(r["day"], r["load"], r["burst"], r["tier"], r["scheduler"])] = r["attainment"]

print(f"{'':16s}" + "".join(f"{p:>20s}" for p in POLICIES))
for tier, label in TIERS.items():
    cells = []
    for policy in POLICIES:
        task = dict(engine="steps", tier=tier, scheduler=policy, kv=POOL, slots=8, scale=4.0, burst=1.0, window=3600.0)
        sim = Simulator(sessions, config(task, compress), cheap).run()
        got = 100 * summarize(sim, horizon)["attainment"]
        ref = shipped.get((DAY, LOAD, 1.0, tier, policy))
        cells.append(f"{got:6.1f}% (report {100 * ref:5.1f})" if ref is not None else f"{got:6.1f}%")
    print(f"{label:16s}" + "".join(f"{c:>20s}" for c in cells))
print("\nShare of sessions meeting their deadline. Deadline order (EDF) wins with a CPU tier; without one the pool holds"
      "\nonly a few sessions' caches and CacheWise, which needs the least new cache, can come out ahead.")
