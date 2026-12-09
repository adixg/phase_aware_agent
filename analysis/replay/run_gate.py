"""The oracle gate: how much deadline attainment does knowing the future add over what history
alone gives? Cheap tables and deadline budgets come from the training days, results from the test days.

    python analysis/replay/run_gate.py --compact data/freeinference/compact --out runs.jsonl
"""

from __future__ import annotations

import argparse
import datetime
import glob
import json
import math
import multiprocessing as mp
import os
import time

import orjson

from analysis.replay import online_sidecar
from analysis.replay.forecast import Forecaster
from analysis.replay.sim import (LOOKAHEAD_DEPTHS, Cheap, Config, Profile, Simulator, build_sessions, reply_time,
                                 summarize)

def days(first: str, last: str) -> list[str]:
    a, b = datetime.date.fromisoformat(first), datetime.date.fromisoformat(last)
    return [str(a + datetime.timedelta(n)) for n in range((b - a).days + 1)]


# in time order: history tables and deadline budgets from the earlier days, results from the later ones.
# "2weeks" (train Aug 23-29, test Aug 30-Sep 5) is what the dag/, online/ and oracle_experiments/ work uses and
# run_gate.py's --span default; "16weeks" is the full trace, train May 17-Jul 11 and test Jul 12-Sep 5.
SPANS = {"2weeks": (days("2026-08-23", "2026-08-29"), days("2026-08-30", "2026-09-05")),
         "16weeks": (days("2026-05-17", "2026-07-11"), days("2026-07-12", "2026-09-05"))}
# The module-level default stays the 16-week split: every scheduling sweep imports it (history tables from
# May 17 - Jul 11), while run_gate.py itself picks its days with --span.
TRAIN_DAYS, TEST_DAYS = SPANS["16weeks"]

PROFILES = {
    "l40s": Profile(decode_ms=22.4, prefill_ms=0.046, overhead_ms=140.0),  # measured, validate.py
    "l40s_offload": Profile(decode_ms=22.4, prefill_ms=0.046, overhead_ms=140.0, reload_ms=0.0022),
    "trace": Profile(decode_ms=4.0, prefill_ms=0.134),                     # FreeInference medians
    # step engine on the L40S, fitted by scripts/step_fit.py to results/traces/stepprof-7408418 (vLLM 0.31, Qwen2.5-7B,
    # chunks of 2048, 457,824 KV tokens): decode steps within 1% (median), prompts alone 1%, beside decoders 4%.
    # Deadlines: time with 7 other requests decoding beside (ref_batch=8).
    "l40s_steps": Profile(decode_ms=0.0, prefill_ms=0.0, step_ms=20.17, step_prefill_ms=0.0630, step_seq_ms=0.102,
                          step_kv_ms=0.0768, step_tokens=2048, step_attn_ms=2.290, step_mix=1.08, ref_batch=8),
    "l40s_steps_offload": Profile(decode_ms=0.0, prefill_ms=0.0, step_ms=20.17, step_prefill_ms=0.0630, step_seq_ms=0.102,
                                  step_kv_ms=0.0768, step_tokens=2048, step_attn_ms=2.290, step_mix=1.08, ref_batch=8,
                                  reload_ms=0.0022),
    # H200, fitted by scripts/step_fit.py to results/traces/stepprof-7411327-h200 (vLLM 0.31, Qwen2.5-7B, chunks of 8192,
    # 2.06M KV tokens): decode steps within 1%, prompts alone 0-4%, beside decoders 2%. (The earlier H200 job, 7408425,
    # measured about 4x slower on every term, a faulty node; not used.) Not checked end to end against a real H200 run.
    # The slot engine's equivalent: one output token per 8-decoder step at a 16K context. CPU tier: PCIe 5,
    # half the L40S host link's time per token. Deadlines: time with 7 other requests decoding beside (ref_batch=8).
    "h200_steps": Profile(decode_ms=0.0, prefill_ms=0.0, step_ms=4.67, step_prefill_ms=0.0225, step_seq_ms=0.007,
                          step_kv_ms=0.0132, step_tokens=8192, step_attn_ms=0.762, step_mix=1.05, ref_batch=8),
    "h200_steps_offload": Profile(decode_ms=0.0, prefill_ms=0.0, step_ms=4.67, step_prefill_ms=0.0225, step_seq_ms=0.007,
                                  step_kv_ms=0.0132, step_tokens=8192, step_attn_ms=0.762, step_mix=1.05, ref_batch=8,
                                  reload_ms=0.0011),
    "h200": Profile(decode_ms=6.42, prefill_ms=0.0225),
    "h200_offload": Profile(decode_ms=6.42, prefill_ms=0.0225, reload_ms=0.0011),
}
BUDGET_QUANTILES = (0.5, 0.75, 0.95)  # classes: a turn draws one at random, whatever its length

# (admission, eviction)
ADMISSION_CHEAP = ["fcfs", "returning", "las", "edf", "llf_cheap", "srpt_cheap"]
ADMISSION_ORACLE = ["llf_oracle", "srpt_oracle"]
ADMISSION_JCT = ["psrpt_cheap", "psrpt_oracle"]   # no deadlines: for mean latency against LAS
ADMISSION_SIGNALS = ["llf_calls", "llf_gaps", "llf_tokens", "srpt_calls", "srpt_gaps", "srpt_tokens"]
# how far ahead is worth seeing: true service and gaps for the next k requests of a turn
ADMISSION_LOOKAHEAD = [f"{f}_la{k}" for f in ("llf", "srpt", "psrpt") for k in LOOKAHEAD_DEPTHS]
PAIRS = [(a, "lru") for a in ADMISSION_CHEAP + ADMISSION_ORACLE + ADMISSION_SIGNALS + ADMISSION_JCT] + \
    [(a, e) for a in ("fcfs", "edf", "llf_cheap", "srpt_cheap") for e in ("cheap", "oracle")] + \
    [(a, "oracle") for a in ADMISSION_ORACLE]
PAIRS_LOOKAHEAD = [(a, "lru") for a in ADMISSION_LOOKAHEAD]   # opt in with --lookahead
# the admission forecaster (analysis/replay/forecast.py), against the same policy with history and with the
# true remaining-call count; opt in with --forecast
ADMISSION_FORECAST = [f"{f}_{v}" for f in ("llf", "srpt", "psrpt") for v in ("predfirst", "predall")] + ["psrpt_calls"]
PAIRS_FORECAST = [(a, "lru") for a in ADMISSION_FORECAST]
# the online forecaster (analysis/replay/online_sidecar.py): admission policies take the A-event forecast, the
# `online` eviction takes the R-event stall forecast; opt in with --online SIDECAR
ADMISSION_ONLINE = [f"{f}_online" for f in ("llf", "srpt", "psrpt")]
PAIRS_ONLINE = [(a, "lru") for a in ADMISSION_ONLINE] + \
    [(a, "online") for a in ("fcfs", "edf", "llf_cheap", "srpt_cheap", "llf_online", "srpt_online")]

# the session oracle split in parts, for deadlines that cover a whole session (--unit session): the true calls left in
# the user's current turn, then also the true number of turns to come, against history and the true call count;
# opt in with --decompose
ADMISSION_DECOMPOSE = [f"{f}_{v}" for f in ("llf", "srpt", "psrpt") for v in ("ucur", "ucount")] + ["psrpt_calls"]
PAIRS_DECOMPOSE = [(a, "lru") for a in ADMISSION_DECOMPOSE]

_G: dict = {}


def default_workers() -> int:
    """Cores this process may use: the Slurm allocation when there is one (sched_getaffinity), and
    two fewer than all on a machine someone is sitting at."""
    n = len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else (os.cpu_count() or 4)
    return n if os.environ.get("SLURM_JOB_ID") else max(1, n - 2)


def load(compact: str, day: str, profile: Profile, reply: str = "recorded", unit: str = "turn"):
    """One day's sessions. A day at a week boundary is in both weeks' releases, with different
    sessions, so compact files may be named WEEK__DAY.json and a day is all of them; a plain DAY.json
    (what run_all.sh extracts) is read when there are none."""
    paths = sorted(glob.glob(os.path.join(compact, f"*__{day}.json"))) or [os.path.join(compact, f"{day}.json")]
    raw = [s for path in paths if os.path.exists(path) for s in orjson.loads(open(path, "rb").read())["sessions"]]
    return build_sessions(raw, profile, reply=reply_time(reply), unit=unit) if raw else []


def find_compress(sessions, slots: int, target: float) -> tuple[float, float]:
    """Compression of session start times that spreads the day's GPU work over a horizon where
    work / (slots * horizon) = target. Returns (compress, horizon)."""
    work = sum(r.ideal for s in sessions for r in s.reqs)
    horizon = work / (slots * target)
    span = max(s.arrival for s in sessions) - min(s.arrival for s in sessions)
    return span / horizon, horizon


def compress_task(a: tuple) -> tuple:
    pn, day, target, slots = a
    return a, find_compress(_G["test"][(pn, day)], slots, target)


def run_one(task: dict) -> dict:
    sessions = _G["test"][(task["profile"], task["day"])]
    profile = PROFILES[task["profile"]]
    cfg = Config(task["slots"], task["kv"] if task["kv"] else math.inf, profile, policy=task["policy"],
                 eviction=task["eviction"], deadline_mode=task["mode"], slack=task["tight"],
                 budgets=tuple(q * task["tight"] for q in _G["quantiles"][task["profile"]]),
                 compress=task["compress"], preempt=task.get("preempt", "none"))
    s = summarize(Simulator(sessions, cfg, _G["cheap"][task["profile"]]).run(), task["horizon"])
    return {**task, **s}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--compact", default="data/freeinference/compact")
    ap.add_argument("--out", required=True)
    ap.add_argument("--profiles", default="l40s")
    ap.add_argument("--span", default="2weeks", choices=list(SPANS),
                    help="which days train the history tables and which are replayed (see SPANS)")
    ap.add_argument("--days", default=None, help="days to replay (default: the span's test days)")
    ap.add_argument("--loads", default="0.5,0.7,0.9")
    ap.add_argument("--kv", default="0", help="pool sizes in tokens, comma separated; 0 = unlimited")
    ap.add_argument("--tight", default="1,2,4", help="multiplier on class budgets, or the slack if proportional")
    ap.add_argument("--mode", default="class", choices=["class", "proportional"])
    ap.add_argument("--slots", type=int, default=8)
    ap.add_argument("--workers", type=int, default=default_workers(),
                    help="worker processes; default: the cores this process may use (Slurm's allocation) "
                         "minus two when that is more than 4")
    ap.add_argument("--lookahead", action="store_true",
                    help="also run the lookahead-depth policies (llf/srpt with the next 1, 2, 4, 8 requests known)")
    ap.add_argument("--forecast", action="store_true",
                    help="also run the policies that take remaining calls from the admission forecaster")
    ap.add_argument("--online", default="", metavar="SIDECAR",
                    help="also run the policies that take the online forecaster's predictions from this sidecar "
                         "file (analysis/replay/online_sidecar.py); only sessions it covers get predictions")
    ap.add_argument("--decompose", action="store_true",
                    help="also run the policies that split a session's future into the current user turn and the "
                         "turns to come (meant for --unit session)")
    ap.add_argument("--only", default="",
                    help="comma list of admission policies to run (default: all selected); lets a forecast "
                         "comparison skip the sweep's other policies")
    ap.add_argument("--reply", default="recorded",
                    help="user pause between turns: recorded, scale:K, fixed:S, exp:MEAN or lognormal:MEDIAN,SIGMA")
    ap.add_argument("--unit", default="turn", choices=["turn", "session"], help="what each deadline covers")
    ap.add_argument("--preempt", default="none", choices=["none", "priority"],
                    help="priority: a waiting request that does not fit may preempt running ones ranked below it")
    args = ap.parse_args()

    t0 = time.time()
    train_days, test_days = SPANS[args.span]
    profiles, days = args.profiles.split(","), (args.days.split(",") if args.days else test_days)
    _G.update(test={}, cheap={}, quantiles={})
    for pn in profiles:
        p = PROFILES[pn]
        train = [s for d in train_days for s in load(args.compact, d, p, args.reply, args.unit)]
        _G["cheap"][pn] = Cheap(train, p)
        z = sorted(x for s in train for x in s.z)
        _G["quantiles"][pn] = [z[int(q * len(z))] for q in BUDGET_QUANTILES]
        forecasters = [Forecaster(train, first_only) for first_only in (True, False)] if args.forecast else []
        print(pn, "budgets (s) at tightness 1:", [round(x, 1) for x in _G["quantiles"][pn]], flush=True)
        del train
        for d in days:
            _G["test"][(pn, d)] = load(args.compact, d, p, args.reply, args.unit)
            for f in forecasters:
                f.annotate(_G["test"][(pn, d)])
            if args.online:
                hit = online_sidecar.annotate(_G["test"][(pn, d)], args.online)
                print(d, "online predictions for", hit, "requests", flush=True)

    loads = [float(x) for x in args.loads.split(",")]
    pairs = PAIRS + (PAIRS_LOOKAHEAD if args.lookahead else []) + (PAIRS_FORECAST if args.forecast else []) + \
        (PAIRS_ONLINE if args.online else []) + (PAIRS_DECOMPOSE if args.decompose else [])
    pairs = list(dict.fromkeys(pairs))
    if args.only:
        keep = set(args.only.split(","))
        pairs = [(a, e) for a, e in pairs if a in keep]
    with mp.get_context("fork").Pool(args.workers) as pool:
        compress = dict(pool.map(compress_task, [(pn, d, l, args.slots) for pn in profiles for d in days for l in loads]))
        for k, v in compress.items():
            print(k, "compress %.2f horizon %.0f s" % v, flush=True)
        tasks = [dict(profile=pn, day=d, load=l, compress=compress[(pn, d, l, args.slots)][0], horizon=compress[(pn, d, l, args.slots)][1], slots=args.slots, reply=args.reply, unit=args.unit, preempt=args.preempt, kv=float(kv),
                      mode=args.mode, tight=float(t), policy=a, eviction=e)
                 for pn in profiles for d in days for l in loads for kv in args.kv.split(",")
                 for t in args.tight.split(",") for a, e in pairs if not (e != "lru" and float(kv) == 0)]
        print(len(tasks), "runs", flush=True)
        with open(args.out, "w") as f:
            for i, r in enumerate(pool.imap_unordered(run_one, tasks, chunksize=4)):
                f.write(json.dumps(r) + "\n")
                if i % 500 == 0:
                    print(i, round(time.time() - t0), "s", flush=True)
    print("done", round(time.time() - t0), "s", flush=True)


if __name__ == "__main__":
    main()
