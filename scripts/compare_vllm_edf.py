"""Compare pressure-replay runs on real vLLM (e.g. POLICY=fcfs vs POLICY=edf): sessions on time and session times.

    python scripts/compare_vllm_edf.py results/traces/pressure-<id>_recompute_pool125000_fcfs \\
                                       results/traces/pressure-<id>_recompute_pool125000_edf

The "predicted" column is the validated simulator's prediction for the same run (scripts/predict_vllm_policies.py).
A session's time runs from its arrival to its last response; it is on time if that is before its deadline (arrival +
scale x time alone, logged by the run). Runs from before deadlines were logged are scored with the same rule.
"""

from __future__ import annotations

import json
import statistics as st
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))


def score(run: Path, scale: float = 4.0) -> dict:
    man = json.load(open(run / "manifest.json"))
    rows = [json.loads(l) for l in open(run / "requests.jsonl")]
    work = json.load(open(man["workload"]))
    speed = man.get("speedup", 1.0)
    if man.get("limit_sessions"):                       # a smoke test replays only the first N sessions
        work["sessions"] = work["sessions"][:man["limit_sessions"]]
    sessions = {s["sid"]: s for s in work["sessions"]}
    deadlines = man.get("deadlines_s")
    if deadlines is None:                                # an older run: the same rule, computed here
        from pressure_replay import session_alone_s
        scale = man.get("deadline_scale", scale)
        deadlines = {sid: s["arrival_s"] / speed + scale * session_alone_s(s) / speed for sid, s in sessions.items()}
    end, n, bad = {}, {}, set()
    for r in rows:
        end[r["sid"]] = max(end.get(r["sid"], 0.0), r["end_s"])
        n[r["sid"]] = n.get(r["sid"], 0) + 1
        if r["error"] is not None:
            bad.add(r["sid"])
    done = [sid for sid in end if n[sid] == len(sessions[sid]["requests"]) and sid not in bad]
    times = {sid: end[sid] - sessions[sid]["arrival_s"] / speed for sid in done}
    on_time = sum(end[sid] <= deadlines[sid] for sid in done)
    pred = Path(man["workload"][:-len(".json")] + ".sim_prediction.json")
    predicted = json.load(open(pred))["on_time_pct"].get(man.get("policy") or "fcfs") if pred.exists() else None
    return {"run": run.name, "policy": man.get("policy") or "fcfs", "predicted": predicted, "sessions": len(sessions),
            "finished": len(done), "errors": len(bad), "on_time_pct": 100 * on_time / len(sessions),
            "mean_s": st.mean(times.values()) if times else float("nan"),
            "p95_s": sorted(times.values())[int(0.95 * (len(times) - 1))] if times else float("nan"),
            "complete": man.get("complete", True)}


def main():
    runs = [Path(a) for a in sys.argv[1:]]
    if not runs:
        sys.exit(__doc__)
    print(f"{'run':52s} {'policy':13s} {'on time':>8s} {'predicted':>10s} {'finished':>9s} {'mean s':>8s} {'p95 s':>8s}")
    for r in runs:
        x = score(r)
        flag = "" if x["complete"] else "  (cut short)"
        pr = "" if x["predicted"] is None else f"{x['predicted']:.1f}%"
        print(f"{x['run']:52s} {x['policy']:13s} {x['on_time_pct']:7.1f}% {pr:>10s} {x['finished']:4d}/{x['sessions']:<4d} "
              f"{x['mean_s']:8.0f} {x['p95_s']:8.0f}{flag}")


if __name__ == "__main__":
    main()
