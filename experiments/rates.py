"""New sessions per hour one L40S is offered at each load of the sweep (sessions with prompts up to the 458K-token
pool): the x axis of the goodput figure. Written as {load: sessions per hour}.

    python experiments/rates.py --days D1,D2,... --loads 0.3,0.5,... --out results/rerun/rates.json
"""
import argparse
import json

from analysis.replay.burst_eval import find_compress_load
from analysis.replay.run_gate import PROFILES, load

ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
ap.add_argument("--days", required=True)
ap.add_argument("--loads", default="0.3,0.5,0.7,0.9,1.1,1.3")
ap.add_argument("--out", required=True)
args = ap.parse_args()
gpu = PROFILES["l40s_steps"]
days = args.days.split(",")
kept = {d: [x for x in load("data/freeinference/compact", d, gpu, reply="fixed:5", unit="session")
            if max(r.prompt for r in x.reqs) <= 457824] for d in days}
out = {}
for ld in (float(x) for x in args.loads.split(",")):
    n, hours = 0, 0.0
    for d in days:
        _, span_s = find_compress_load(kept[d], gpu, 8, ld)
        n += len(kept[d])
        hours += span_s / 3600
    out[str(ld)] = n / hours
json.dump(out, open(args.out, "w"))
print("sessions per hour by load:", {k: round(v, 2) for k, v in out.items()})
