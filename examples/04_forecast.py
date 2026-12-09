"""Example 4: what the rollout forecaster predicts for a session's remaining time, and how far off it is.

The forecaster (P1 next tool + P2 tool duration + P3 later turns, simulated forward; report §5 and §7) gives, at
every admitted request, a distribution of the session's remaining system time. This prints one session's forecasts
(median and 10-90% range) against the true remaining time, then the log-scale error sigma over the test days
(1.81 on Aug 23 - Sep 1; the report's 1.77 is over Aug 16 - Sep 1), against the 0.3 that forecast-driven give-up
needs. Needs `make data` first (it unpacks the forecasts for the test days).

    python examples/04_forecast.py [SESSION_ID]
"""
import json
import math
import statistics
import sys
from collections import defaultdict

rows = defaultdict(list)
with open("data/herfc/rollout.jsonl") as fh:
    for line in fh:
        r = json.loads(line)
        rows[r["session"]].append(r)

sid = sys.argv[1] if len(sys.argv) > 1 else max((s for s in rows if len(rows[s]) >= 12), key=lambda s: (rows[s][0]["day"], s))
print(f"session {sid[:12]}..., {rows[sid][0]['day']}: remaining system time in seconds\n")
print(f"{'turn':>4s} {'step':>4s} {'actual':>9s} {'median':>9s} {'10%':>9s} {'90%':>9s}  inside 10-90%?")
for r in sorted(rows[sid], key=lambda r: (r["turn"], r["step"]))[:15]:
    q = r["q"]
    inside = q["0.1"] <= r["actual"] <= q["0.9"]
    print(f"{r['turn']:4d} {r['step']:4d} {r['actual']:9.0f} {q['0.5']:9.0f} {q['0.1']:9.0f} {q['0.9']:9.0f}  {'yes' if inside else 'no'}")

err = [math.log(max(r["actual"], 1.0) / max(r["q"]["0.5"], 1.0)) for rs in rows.values() for r in rs if r["actual"] > 0]
sigma = statistics.pstdev(err)
print(f"\nover {len(err):,} requests (Aug 23 - Sep 1): log-scale error sigma = {sigma:.2f}, a typical factor of "
      f"{math.exp(sigma):.1f}x; forecast-driven give-up needs sigma near 0.3 (a factor of 1.35x).")
