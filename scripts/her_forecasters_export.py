"""Forecasts of a session's remaining time at every admitted request, from track 1's three table predictors, for the
replay's give-up policies (sim.py Config.pred_table, burst_eval --pred-table).

    cd <track1 checkout> && PYTHONPATH=.:<this repo>/scripts python <this repo>/scripts/her_forecasters_export.py OUTDIR

Three forecasters, each fitted on --fit-first..--fit-last (her compare protocol's fit window, May 17 - Aug 15) and run
on every A event (request admitted) of --first..--last (her tune and validation weeks):

  turn      the online turn forecaster (prediction/predictor/online_baseline.py, chain cat+hist): the time left in the
            current user turn. Its target is the turn's, so the replay scales its own remaining time by forecast/actual.
  session   her time-left table (session_baseline.SessionTimeForecaster, table_time_left: histpath, harness) at the
            turn's start, less the time the turn has used since: the session's time left.
  rollout   the session's time left by simulation (--samples per request): the tool table (table_next_tool) draws the
            next tool or the turn's end, the duration table (table_duration) the round's time, each call adds the
            session's GPU work per call so far; at the turn's end, the session table adds the later turns' time if its
            fut_turns forecast draws one more.

Times are her rows' units: the system's own seconds (modelled GPU work plus round times, not user pauses). Each output
row: session, day, turn, step, and per forecaster the actual value of its target and its quantiles at QUANTILES.
Writes OUTDIR/{turn,session,rollout}.jsonl.
"""

from __future__ import annotations

import argparse
import bisect
import csv
import gc
import gzip
import json
import math
import multiprocessing as mp
import random
from collections import defaultdict
from pathlib import Path

import numpy as np

from analysis.dag import duration_eval_16w as D
from analysis.dag import splits, tool_eval
from analysis.dag.session_eval import load as load_sessions
from prediction.predictor.duration_baseline import DurationForecaster
from prediction.predictor.session_baseline import SessionForecaster, SessionTimeForecaster
from prediction.predictor.tool_baseline import CLASSES, END, ToolForecaster
from turn_forecast_eval import CHAINS, Turn, load as load_turn_rows

ONLINE = "data/freeinference/dag_all/online_rows.csv.gz"
SESSIONS = "data/freeinference/dag_all/session_rows.csv.gz"
QUANTILES = (0.01, 0.02, 0.05, 0.1, 0.125, 0.2, 0.3, 0.5, 0.7, 0.9)
GRID = np.linspace(0.005, 0.995, 64)          # a marginal as 64 quantiles: draw one by index
MAX_STEPS = 150
CATS = [c for c in tool_eval.CATS]


def admissions(days) -> list[dict]:
    """A rows in session order, with what a rollout starts from: the previous tools, the turn's tool counts, the
    previous round's time, each tool category's last round time so far in the session, the work so far."""
    days, out, sid, seen = set(days), [], None, {}
    with gzip.open(ONLINE, "rt", newline="") as fh:
        for r in csv.DictReader(fh):
            if r["day"] not in days:
                continue
            if r["session"] != sid:
                sid, seen = r["session"], {}
            if r["event"] == "R":
                if r["stall_s"] != "":
                    seen[r["prev1_cat"]] = min(float(r["stall_s"]), D.CAP_MS / 1000)
                continue
            f = lambda k: float(r[k]) if r[k] != "" else None
            out.append({"session": sid, "day": r["day"], "turn": int(r["turn"]), "step": int(r["step"]),
                        "harness": r["harness"], "model": r["model"] or None,
                        "prev": [r["prev1_cat"] or None, r["prev2_cat"] or None, r["prev3_cat"] or None],
                        "counts": {c: float(r[f"cat_{c}"] or 0) for c in CATS},
                        "lastround": f("prev1_round_s"), "seen": dict(seen),
                        "attained": f("attained_work_s") or 0.0, "rem_path": f("rem_path_s")})
    return out


class Rollout:
    def __init__(self, tool, dur, sess_time, sess_turns, work_default, samples):
        self.tool, self.dur, self.st, self.sn, self.w0, self.samples = tool, dur, sess_time, sess_turns, work_default, samples
        self.tc, self.dc = {}, {}

    def tool_cdf(self, row):
        k = self.tool.inputs(row)
        if k not in self.tc:
            self.tc[k] = np.cumsum(self.tool.proba(row))
        return self.tc[k]

    def dur_q(self, row):
        k = self.dur.inputs(row)
        if k not in self.dc:
            m = self.dur.marginal(row)
            self.dc[k] = np.array([m.quantile(float(p)) for p in GRID]) / 1000
        return self.dc[k]

    def draw(self, a: dict, srow: dict | None, rng: random.Random) -> list[float]:
        w = a["attained"] / a["step"] if a["step"] > 0 else self.w0.get(a["harness"], self.w0[None])
        later = None
        if srow is not None:                             # the later turns: P(one more) and their time
            _, turns, _ = self.sn.marginals(srow)
            more = 1.0 - turns.mass[bisect.bisect_right(turns.values, 0)] / turns.mass[-1]
            nxt = dict(srow, turn_idx=srow["turn_idx"] + 1)
            m = self.st.marginal(nxt, "rem_path_s")
            later = (more, np.array([m.quantile(float(p)) for p in GRID]))
        out = []
        for _ in range(self.samples):
            prev, counts, seen = list(a["prev"]), dict(a["counts"]), dict(a["seen"])
            last, step, total = a["lastround"], a["step"], w
            for _ in range(MAX_STEPS):
                dom = max(counts, key=counts.get) if max(counts.values()) > 0 else None
                row = {"step": step, "prev1_cat": prev[0], "prev2_cat": prev[1], "prev3_cat": prev[2],
                       "harness": a["harness"], "model": a["model"], "dom": dom}
                c = CLASSES[min(len(CLASSES) - 1, int(np.searchsorted(self.tool_cdf(row), rng.random())))]
                if c == END:
                    break
                d = self.dur_q({"cat": c, "cat2": prev[0], "width": None, "prevdur": last, "samecat": seen.get(c),
                                "harness": a["harness"], "model": a["model"]})[int(rng.random() * len(GRID))]
                total += d + w
                seen[c], last, step = d, d, step + 1
                prev = [c, prev[0], prev[1]]
                counts[c] = counts.get(c, 0) + 1
            if later is not None and rng.random() < later[0]:
                total += later[1][int(rng.random() * len(GRID))]
            out.append(total)
        return out


_G: dict = {}


def log_bin(x: float, width: float = 0.02) -> float:
    """x rounded to a 2%-wide log bin (0 kept). Her hierarchy caches every group's whole distribution with its parent's
    mixed in (lru_cache without a bound), so a target with ~1e5 distinct values makes each cached group ~1e5 atoms and
    a rollout touching hundreds of groups runs out of memory; binned, a group holds at most ~700 values."""
    return 0.0 if x <= 0 else float(math.exp(round(math.log(x) / width) * width))


def bound_caches(*models, limit: int = 2000) -> None:
    """Drop a hierarchy's cached distributions once it holds more than `limit` groups (a backstop to log_bin)."""
    for m in models:
        for attr in ("h", "calls", "turns", "after", "stall"):
            v = getattr(m, attr, None)
            for h in (v.values() if isinstance(v, dict) else [v]):
                if hasattr(h, "distribution_for_key") and h.distribution_for_key.cache_info().currsize > limit:
                    h.distribution_for_key.cache_clear()


def roll_chunk(items):
    ro, out = _G["ro"], []
    bound_caches(ro.tool, ro.dur, ro.st, ro.sn)
    for a, srow, actual in items:
        rng = random.Random(f"{a['session']}:{a['turn']}:{a['step']}")
        q = np.quantile(ro.draw(a, srow, rng), QUANTILES)
        out.append({"session": a["session"], "day": a["day"], "turn": a["turn"], "step": a["step"], "actual": actual,
                    "q": dict(zip(map(str, QUANTILES), map(float, q)))})
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("out")
    ap.add_argument("--fit-first", default="2026-05-17")
    ap.add_argument("--fit-last", default="2026-08-15")
    ap.add_argument("--first", default="2026-08-16")
    ap.add_argument("--last", default="2026-09-01")
    ap.add_argument("--samples", type=int, default=32)
    ap.add_argument("--workers", type=int, default=12)
    ap.add_argument("--only", default="turn,session,rollout")
    ap.add_argument("--resume", action="store_true", help="rollout: skip the requests already written, append")
    ap.add_argument("--tool-levels", default="cat,cat2,cat3,harness,dom",
                    help="the next-tool table's chain after the step (her table_next_tool); '' = the step alone (ablation)")
    ap.add_argument("--name", default="rollout", help="rollout output: OUTDIR/NAME.jsonl")
    args = ap.parse_args()
    fit, test = splits.days(args.fit_first, args.fit_last), splits.days(args.first, args.last)
    assert fit[-1] < test[0]
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    only = set(args.only.split(","))
    qs = list(map(str, QUANTILES))

    adm = admissions(test)
    print(f"{len(adm):,} admitted requests on {test[0]}..{test[-1]}", flush=True)

    if "turn" in only:                                   # the online turn forecaster, as before, on this split
        rows = load_turn_rows(fit + test)
        model = Turn([r for r in rows if r["day"] in set(fit)], "rem_path_s", CHAINS["cat+hist"], 320)
        with open(out / "turn.jsonl", "w") as fh:
            for r in (r for r in rows if r["day"] in set(test)):
                _, m, _ = model.h.distribution(model.inputs(r))
                q = [m[0].quantile(float(p)) / 1000 for p in QUANTILES]
                fh.write(json.dumps({"session": r["session"], "day": r["day"], "turn": r["turn"], "step": r["step"],
                                     "actual": r["rem_path_s"], "q": dict(zip(qs, q))}) + "\n")
        del rows, model
        gc.collect()
        print("turn forecaster written", flush=True)

    srows = load_sessions(SESSIONS, fit + test)
    for r in srows:                                      # bounded distributions (see log_bin)
        r["rem_path_s"] = log_bin(r["rem_path_s"])
    sfit = [r for r in srows if r["day"] in set(fit)]
    st = SessionTimeForecaster(sfit, ("histpath", "harness"), 20)
    by_turn = {(r["session"], r["turn_idx"]): r for r in srows if r["day"] in set(test)}
    turn0 = {(a["session"], a["turn"]): a["rem_path"] for a in adm if a["step"] == 0}

    def actual_session(a):                               # the session's time left at this request
        s, t0 = by_turn.get((a["session"], a["turn"])), turn0.get((a["session"], a["turn"]))
        if s is None or t0 is None or a["rem_path"] is None:
            return None, None
        used = t0 - a["rem_path"]
        return s, max(0.0, s["rem_path_s"] - used)

    if "session" in only:
        with open(out / "session.jsonl", "w") as fh:
            for a in adm:
                s, actual = actual_session(a)
                if s is None:
                    continue
                m = st.marginal(s, "rem_path_s")
                used = turn0[(a["session"], a["turn"])] - a["rem_path"]
                q = [max(0.0, m.quantile(float(p)) - used) for p in QUANTILES]
                fh.write(json.dumps({"session": a["session"], "day": a["day"], "turn": a["turn"], "step": a["step"],
                                     "actual": actual, "q": dict(zip(qs, q))}) + "\n")
        print("session forecaster written", flush=True)

    if "rollout" in only:
        levels = tuple(x for x in args.tool_levels.split(",") if x)
        tool = ToolForecaster(tool_eval.load(ONLINE, fit), levels, 80)
        gc.collect()
        drows = D.load(ONLINE, fit)
        for r in drows:
            r["dur_ms"] = log_bin(r["dur_ms"])
        dur = DurationForecaster(drows, ("cat", "samecat", "prevdur"), 20)
        del drows
        sn = SessionForecaster(sfit, ("histpath", "harness"), 20)
        work = defaultdict(list)                         # GPU work per call, for a turn's first call
        for a in admissions(splits.days(args.fit_first, args.fit_last)[-14:]):
            if a["step"] > 0:
                work[a["harness"]].append(a["attained"] / a["step"])
        w0 = {h: float(np.median(v)) for h, v in work.items()}
        w0[None] = float(np.median([x for v in work.values() for x in v]))
        _G["ro"] = Rollout(tool, dur, st, sn, w0, args.samples)
        gc.collect()
        done = set()                                     # --resume: requests already in rollout.jsonl
        name = out / f"{args.name}.jsonl"
        if args.resume and name.exists():
            for line in open(name):
                r = json.loads(line)
                done.add((r["session"], r["turn"], r["step"]))
        items = []
        for a in adm:
            s, actual = actual_session(a)
            if s is not None and (a["session"], a["turn"], a["step"]) not in done:
                items.append((a, s, actual))
        del adm
        gc.collect()
        gc.freeze()        # workers then leave the parent's objects alone, so fork's shared pages stay shared
        chunks = [items[i:i + 2000] for i in range(0, len(items), 2000)]
        print(f"rollout: {len(items):,} requests x {args.samples} samples, {len(chunks)} chunks", flush=True)
        with mp.get_context("fork").Pool(args.workers, maxtasksperchild=20) as pool, \
                open(name, "a" if args.resume else "w") as fh:
            for i, rows in enumerate(pool.imap(roll_chunk, chunks), 1):
                for r in rows:
                    fh.write(json.dumps(r) + "\n")
                if i % 10 == 0 or i == len(chunks):
                    print(f"  {i}/{len(chunks)}", flush=True)
        print("rollout forecaster written", flush=True)


if __name__ == "__main__":
    main()
