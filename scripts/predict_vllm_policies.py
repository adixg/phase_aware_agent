"""What the validated L40S step engine predicts for each real-vLLM policy run (scripts/submit_vllm_policies.sh): the
pressure workload, 125K-token pool without a CPU tier, 8 requests at once, deadline 4x. Each policy as vLLM can run it:
an order only, with vLLM's LRU eviction (no Continuum pins, no CacheWise eviction, no backfill).

    PYTHONPATH=. python scripts/predict_vllm_policies.py workloads/pressure_2026-08-16.json
Writes WORKLOAD.sim_prediction.json, which scripts/compare_vllm_edf.py prints next to the measured runs.
"""

from __future__ import annotations

import json
import sys

from analysis.replay.sim import Cheap, Config, Simulator, build_sessions
from analysis.replay.validate_pressure import sessions_of

sys.path.insert(0, "scripts")
from vllm_priorities import PROFILE, TRAIN_DAYS, scaled_day  # noqa: E402

POLICIES = {"fcfs": dict(policy="fcfs"), "edf": dict(policy="edf"), "srpt": dict(policy="srpt_cheap"),
            "lst": dict(policy="llf_cheap"), "las": dict(policy="las"), "continuum": dict(policy="continuum"),
            "cachewise": dict(policy="fewest"), "myedf": dict(policy="edf_giveup_pred", pred_quantile=0.01),
            "myedf_oracle": dict(policy="edf_giveup_oracle")}


def main():
    path = sys.argv[1]
    work = json.load(open(path))
    sessions = build_sessions(sessions_of(work, 1.0), PROFILE, unit="session")
    cheap = Cheap(build_sessions([s for d in TRAIN_DAYS for s in scaled_day(d)], PROFILE, unit="session"), PROFILE)
    table = {}                                          # the rollout forecasts, as burst_eval reads them
    for line in open("data/herfc/rollout.jsonl"):
        r = json.loads(line)
        table.setdefault(r["session"], []).append(((r["turn"], r["step"]), (r["actual"], {float(k): v for k, v in r["q"].items()})))
    table = {(sid, i): f for sid, rows in table.items() for i, (_, f) in enumerate(sorted(rows))}
    out = {}
    for name, extra in POLICIES.items():
        cfg = Config(slots=8, kv_tokens=125000, profile=PROFILE, deadline_mode="proportional", slack=4.0,
                     shared_prefill=False, pred_table=table if name == "myedf" else None, **extra)
        sim = Simulator(sessions, cfg, cheap).run()
        out[name] = 100 * sum(not t.missed for t in sim.turns) / len(sim.turns)
        print(f"{name:13s} {out[name]:5.1f}% on time", flush=True)
    json.dump({"setting": "recompute, 125K pool, 8 requests, deadline 4x, L40S step engine", "on_time_pct": out},
              open(path[:-len(".json")] + ".sim_prediction.json", "w"), indent=1)


if __name__ == "__main__":
    main()
