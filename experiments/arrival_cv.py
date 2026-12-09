"""How bursty each burst level is: the coefficient of variation of session inter-arrival times at load 0.9 (1 is a
Poisson process), averaged over the days. Written as {"fi:BURST": cv}, the key the figure script reads.

    python experiments/arrival_cv.py --days D1,D2,... --out results/rerun/cv.json
"""
import argparse
import json
import statistics

from analysis.replay.burst_eval import config, find_compress_load
from analysis.replay.run_gate import PROFILES, load
from analysis.replay.sim import arrival_time

ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
ap.add_argument("--days", required=True)
ap.add_argument("--out", required=True)
args = ap.parse_args()
gpu = PROFILES["l40s_steps"]
out = {}
for burst in (1, 2, 4, 8, 16):
    cvs = []
    for d in args.days.split(","):
        s = [x for x in load("data/freeinference/compact", d, gpu, reply="fixed:5", unit="session")
             if max(r.prompt for r in x.reqs) <= 457824]
        compress, _ = find_compress_load(s, gpu, 8, 0.9)
        cfg = config(dict(engine="steps", tier="CPU tier 3.2x, shared link", scheduler="EDF + LRU", kv=457824.0,
                          slots=8, scale=4.0, burst=float(burst), window=3600.0), compress)
        t = sorted(arrival_time(x.arrival, cfg) for x in s)
        gaps = [b - a for a, b in zip(t, t[1:])]
        cvs.append(statistics.pstdev(gaps) / statistics.mean(gaps))
    out[f"fi:{burst}"] = statistics.mean(cvs)
json.dump(out, open(args.out, "w"))
print("inter-arrival CV by burst level:", {k: round(v, 2) for k, v in out.items()})
