"""Summarize a results folder, and check a rerun against the results behind the report.

For every sweep file in DIR, prints the share of sessions on time per (memory tier, policy, load, burst), pooled
over the days in the file. With --against (default results/sweeps), each row is also matched to the report's row for
the same day, tier, policy, load and burst, and the largest difference is printed.

    python experiments/compare.py results/rerun
"""
import argparse
import collections
import json
from pathlib import Path

KEY = ("day", "tier", "scheduler", "load", "burst")

ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
ap.add_argument("dir")
ap.add_argument("--against", default="results/sweeps")
args = ap.parse_args()


def rows(path):
    return [json.loads(line) for line in open(path)]


# "Your EDF" (My EDF (give-up + backfill)) has two sets of rows in results/sweeps: the first runs with an earlier
# turn-level forecaster, and the r_* reruns with the rollout forecaster that the report uses; as in
# scripts/final_slides.py, the r_* rows win.
MINE = "My EDF (give-up + backfill)"
ref = {}
for p in sorted(Path(args.against).glob("*.jsonl")):
    for r in rows(p):
        k = tuple(r[x] for x in KEY)
        if k not in ref or (r["scheduler"] == MINE and p.name.startswith("r_")):
            ref[k] = r["attainment"]
for p in sorted(Path(args.dir).glob("*.jsonl")):
    rs = rows(p)
    g = collections.defaultdict(lambda: [0.0, 0])
    for r in rs:
        k = (r["tier"], r["scheduler"], r["load"], r["burst"])
        g[k][0] += r["attainment"] * r["turns"]
        g[k][1] += r["turns"]
    print(f"\n== {p}: {len(rs)} rows, % of sessions on time")
    for (tier, sch, ld, b), (a, n) in sorted(g.items()):
        print(f"  {tier[:9]:9s}  load {ld:<4} burst {b:<4} {sch:52s} {100 * a / n:6.1f}")
    diffs = [abs(r["attainment"] - ref[k]) for r in rs if (k := tuple(r[x] for x in KEY)) in ref]
    if diffs:
        print(f"  matched {len(diffs)} of {len(rs)} rows to {args.against}: "
              f"largest difference {100 * max(diffs):.2f} points" + ("  (identical)" if max(diffs) == 0 else ""))
