"""Predicted time left in the session at every request, for the least-slack policy (analysis/replay/timeleft_gates.py).

    python -m analysis.replay.timeleft_sidecar --week tune          # forecasts for Aug 9-15, models fitted on May 17 - Aug 8
    python -m analysis.replay.timeleft_sidecar --week validation    # forecasts for Aug 16-22, models fitted on May 17 - Aug 15

At event A of each request (it is admitted; its response does not exist yet) the time the session still needs is

    rest of the current turn  +  the user turns still to come  +  5 s per expected later turn (the replay's fixed reply)

where a turn's time is the system's own: modelled GPU work plus the round times between requests. Three variants:

    hist   rest of turn: a history table (step bucket, previous tool) of the turn's remaining time;
           turns to come: the turn-index-only table of their time                              (no predictor)
    p3     rest of turn as in hist; turns to come: predictor 3's chain refitted on that target   (predictor 3)
    comb   rest of turn simulated forward with predictor 1 (the next tool, or the turn ends) and predictor 2 (how
           long that tool takes), the model's own time per request drawn from history; turns to come as in p3
                                                                                               (all three)

Each variant gives a distribution, built from the two parts assumed independent: evenly spaced percentiles of every
table distribution (so the same situation always gets the same forecast) and, for comb, simulated rests of the turn; the file holds its mean
and 50th, 70th, 80th and 90th percentiles in seconds, keyed by (session, turn, step) as in the DAG rows. The models use
the settings the predictors froze (data/freeinference/tools16w, duration16w, session16w). Only data before the scored
week is used to fit anything.
"""

from __future__ import annotations

import argparse
import bisect
import csv
import gzip
import json
import multiprocessing as mp
import os
import random
import time
from collections import defaultdict

import numpy as np

from analysis.dag import duration_eval_16w as D
from analysis.dag import splits, tool_eval
from analysis.dag.dataset import CATS
from analysis.dag.session_eval import load as load_sessions
from prediction.predictor.duration_baseline import CAP_MS, DurationForecaster
from prediction.predictor.online_baseline import Hierarchy, step_bucket
from prediction.predictor.session_baseline import SessionTimeForecaster
from prediction.predictor.tool_baseline import CLASSES, END, ToolForecaster

ONLINE = "data/freeinference/dag_all/online_rows.csv.gz"
SESSIONS = "data/freeinference/dag_all/session_rows.csv.gz"
OUT = "data/freeinference/timeleft"
VARIANTS = ("hist", "p3", "comb")
QUANTILES = (0.5, 0.7, 0.8, 0.9)
REPLY_S = 5.0            # the replay's fixed pause before each later user turn
N_REST, N_FUTURE = 16, 200       # rest-of-turn draws (random only for comb), percentile points of the future
MAX_STEPS = 200          # a simulated turn is cut off here (the longest turns in the trace run to a few hundred requests)
HIST_STRENGTH = 80


class FutureTimeForecaster(SessionTimeForecaster):
    """Predictor 3's chain on the time of the turns after the current one (and how many there are)."""
    TARGETS = ("fut_path_s", "fut_turns")


def windows(week: str) -> tuple[tuple, tuple]:
    return (splits.FIT_DAYS, splits.TUNE_DAYS) if week == "tune" else (splits.FIT_DAYS + splits.TUNE_DAYS, splits.VALIDATION_DAYS)


def frozen(folder: str) -> dict:
    return json.load(open(os.path.join("data/freeinference", folder, "frozen.json")))


def scan_online(path: str, train_days, test_days):
    """One pass over the request rows. Returns the history table's training rows (A events of the fit days), the
    model's own time per request (work at A minus work at R of the same request), and the state of every request of
    the scored week at its A event, including the last time each tool took earlier in the session (rounds before
    this one only: a round's time is known when the next request starts)."""
    train_days, test_days = set(train_days), set(test_days)
    hist_rows, work_a, work_r, test = [], {}, {}, []
    sid, seen = None, {}
    with gzip.open(path, "rt", newline="") as fh:
        for r in csv.DictReader(fh):
            day = r["day"]
            if day not in train_days and day not in test_days:
                continue
            if r["session"] != sid:
                sid, seen = r["session"], {}
            key = (r["session"], int(r["turn"]), int(r["step"]))
            if r["event"] == "R":
                if day in train_days:
                    work_r[key] = float(r["rem_work_s"])
                if r["stall_s"] != "":
                    seen[r["prev1_cat"]] = min(float(r["stall_s"]), CAP_MS / 1000)
                continue
            if day in train_days:
                hist_rows.append(((step_bucket(int(r["step"])), r["prev1_cat"] or None), (round(float(r["rem_path_s"])),)))
                work_a[key] = float(r["rem_work_s"])
            else:
                test.append({"session": r["session"], "day": day, "turn": key[1], "step": key[2], "harness": r["harness"],
                             "rem_path_s": float(r["rem_path_s"]),
                             "prev": [r["prev1_cat"] or None, r["prev2_cat"] or None, r["prev3_cat"] or None],
                             "counts": [int(float(r[f"cat_{c}"] or 0)) for c in CATS],
                             "prevdur": min(float(r["prev1_round_s"]), CAP_MS / 1000) if r["prev1_round_s"] else None,
                             "samecat": dict(seen)})
    ideal = [work_a[k] - work_r[k] for k in work_a if k in work_r]
    return hist_rows, np.array([x for x in ideal if x > 0]), test


class Sampler:
    """Draws from a hierarchy's distribution for an input tuple, cached by that tuple."""

    def __init__(self, hierarchy, scale=1.0):
        self.h, self.scale, self.cache = hierarchy, scale, {}

    def table(self, inputs):
        if inputs not in self.cache:
            m = self.h.distribution(inputs)[1][0]
            total = m.mass[-1]
            self.cache[inputs] = ([v * self.scale for v in m.values], [m.mass[i + 1] / total for i in range(len(m.values))])
        return self.cache[inputs]

    def draw(self, inputs, rng):
        values, cum = self.table(inputs)
        return values[min(bisect.bisect_right(cum, rng.random()), len(values) - 1)]

    def grid(self, inputs, n):
        """n evenly spaced percentiles of the distribution, at (k + 0.5) / n: deterministic, so the same inputs always
        give the same points and a forecast does not jitter from one request to the next."""
        key = (inputs, n)
        if key not in self.cache:
            values, cum = self.table(inputs)
            self.cache[key] = [values[min(bisect.bisect_left(cum, (k + 0.5) / n), len(values) - 1)] for k in range(n)]
        return self.cache[key]

    def mean(self, inputs):
        values, cum = self.table(inputs)
        return sum(v * (c - p) for v, c, p in zip(values, cum, [0.0] + cum[:-1]))


_G: dict = {}


def dominant(counts):
    top = max(counts)
    return CATS[counts.index(top)] if top > 0 else None      # as analysis/dag/tool_eval.py works it out


def tool_table(state):
    """Cumulative probabilities of the 17 classes for a simulated state, cached by the model's input tuple."""
    tm = _G["tool_model"]
    inputs = tm.inputs(state)
    cache = _G["tool_cache"]
    if inputs not in cache:
        p = tm.proba(state)
        cache[inputs] = list(np.cumsum(p))
    return cache[inputs]


def rollout(row, rng) -> list[float]:
    """N_REST simulated rests of the turn, in seconds, from this request's admission to the turn's end."""
    tm, dm, dur, ideal = _G["tool_model"], _G["dur_model"], _G["dur_sampler"], _G["ideal"]
    out = []
    for _ in range(N_REST):
        step, p1, p2, p3 = row["step"], *row["prev"]
        counts, last, prevdur, total = list(row["counts"]), dict(row["samecat"]), row["prevdur"], 0.0
        for _ in range(MAX_STEPS):
            total += ideal[int(rng.random() * len(ideal))]
            state = {"step": step, "prev1_cat": p1, "prev2_cat": p2, "prev3_cat": p3, "harness": row["harness"],
                     "dom": dominant(counts), "prev1_errors": None, "prev1_finish": None, "prev1_width": None,
                     "prev1_result_tokens": None, "model": None}
            cum = tool_table(state)
            cls = CLASSES[min(bisect.bisect_right(cum, rng.random()), len(CLASSES) - 1)]
            if cls == END:
                break
            d = dur.draw(dm.inputs({"cat": cls, "samecat": last.get(cls), "prevdur": prevdur, "cat2": p1, "width": 1.0,
                                    "harness": row["harness"], "model": None}), rng)
            total += d
            last[cls], prevdur = d, d
            p1, p2, p3 = cls, p1, p2
            if cls in CATS:
                counts[CATS.index(cls)] += 1
            step += 1
        out.append(total)
    return out


def parts(row, rng) -> dict:
    """For each variant: the rest-of-turn points, the turns-to-come points, and the expected pauses before later turns.
    The forecast of the system's own time left is every rest point plus every future point (the two independent)."""
    hist, fut = _G["hist_sampler"], _G["fut"]
    turn_row = _G["turns"].get((row["session"], row["turn"]))
    rest_hist = hist.grid((step_bucket(row["step"]), row["prev"][0]), N_REST)
    rest = {"hist": rest_hist, "p3": rest_hist, "comb": rollout(row, rng)}
    out = {}
    for v in VARIANTS:
        model = fut["base"] if v == "hist" else fut["p3"]
        if turn_row is None:
            future, pauses = [0.0], 0.0
        else:
            future = model["path"].grid(model["fc"].inputs(turn_row), N_FUTURE)
            pauses = REPLY_S * model["turns"].mean(model["fc"].inputs(turn_row))
        out[v] = (np.array(rest[v], dtype=float), np.array(future, dtype=float), pauses)
    return out


def totals(rest, future) -> np.ndarray:
    return (rest[:, None] + future[None, :]).ravel()


def forecast_chunk(chunk):
    """The scheduler's file: the time left including the replay's fixed pauses, as a mean and percentiles."""
    idx, rows = chunk
    rng = random.Random(1000 + idx)
    lines = []
    for row in rows:
        line = [row["session"], row["turn"], row["step"]]
        for v, (rest, future, pauses) in parts(row, rng).items():
            total = totals(rest, future) + pauses
            line += [round(float(total.mean()), 2)] + [round(float(x), 2) for x in np.quantile(total, QUANTILES)]
        lines.append(line)
    return lines


def setup(train_days, test_days) -> list[dict]:
    """Fit every model on the training days (into _G) and return the scored days' requests, each at its A event."""
    t0 = time.time()
    hist_rows, ideal, test = scan_online(ONLINE, train_days, test_days)
    print(f"  {len(test):,} requests to forecast; history table from {len(hist_rows):,} requests; {len(ideal):,} request times", flush=True)
    c1, c2, c3 = frozen("tools16w"), frozen("duration16w"), frozen("session16w")
    tool_rows = tool_eval.load(ONLINE, train_days)
    _G["tool_model"] = ToolForecaster(tool_rows, tuple(c1["levels"]), c1["strength"])
    del tool_rows
    dur_rows = D.load(ONLINE, train_days)
    _G["dur_model"] = DurationForecaster(dur_rows, tuple(c2["levels"]), c2["strength"])
    del dur_rows
    _G["dur_sampler"] = Sampler(_G["dur_model"].h, scale=1 / 1000)
    _G["hist_sampler"] = Sampler(Hierarchy(hist_rows, strength=HIST_STRENGTH))
    del hist_rows
    _G["ideal"], _G["tool_cache"] = list(ideal), {}
    srows = load_sessions(SESSIONS, train_days + test_days)
    strain = [r for r in srows if r["day"] in set(train_days)]
    _G["turns"] = {(r["session"], r["turn"]): r for r in srows if r["day"] in set(test_days)}
    _G["fut"] = {}
    for name, levels, strength in (("base", (), c3["baseline_strength"]), ("p3", tuple(c3["levels"]), c3["strength"])):
        fc = FutureTimeForecaster(strain, levels, strength)
        _G["fut"][name] = {"fc": fc, "path": Sampler(fc.h["fut_path_s"]), "turns": Sampler(fc.h["fut_turns"])}
    print(f"  models fitted in {time.time() - t0:.0f} s", flush=True)
    return test


def build(week: str, workers: int = 3) -> str:
    t0 = time.time()
    train_days, test_days = windows(week)
    print(f"week {week}: forecasts for {test_days[0]} to {test_days[-1]}, fitted on {train_days[0]} to {train_days[-1]}", flush=True)
    test = setup(train_days, test_days)
    by_session = defaultdict(list)
    for row in test:
        by_session[row["session"]].append(row)
    sessions = list(by_session.values())
    chunks = [(i, [row for s in sessions[i::workers * 8] for row in s]) for i in range(workers * 8)]
    with mp.get_context("fork").Pool(workers) as pool:
        parts = pool.map(forecast_chunk, chunks)
    os.makedirs(OUT, exist_ok=True)
    out = os.path.join(OUT, f"sidecar_{week}.csv.gz")
    with gzip.open(out, "wt", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["session", "turn", "step"] + [f"{v}_{s}" for v in VARIANTS for s in ("mean",) + tuple(f"q{int(q * 100)}" for q in QUANTILES)])
        for part in parts:
            w.writerows(part)
    print(f"  {sum(len(p) for p in parts):,} forecasts -> {out} in {time.time() - t0:.0f} s", flush=True)
    return out


def annotate(sessions, path: str) -> int:
    """Attach the forecasts to the replay's requests. A request is found by its session, its user turn and its place in
    that turn, which is how the DAG rows count them, whatever the replay's deadline unit."""
    table = {}
    with gzip.open(path, "rt", newline="") as fh:
        rd = csv.reader(fh)
        header = next(rd)
        cols = header[3:]
        for r in rd:
            table[(r[0], int(r[1]), int(r[2]))] = {c: float(x) for c, x in zip(cols, r[3:])}
    hit = 0
    for s in sessions:
        place, seen = 0, None
        for r in s.reqs:
            place = place + 1 if r.uturn == seen else 0
            seen = r.uturn
            f = table.get((s.sid, r.uturn, place))
            if f is not None:
                r.pred_tl = f
                hit += 1
    return hit


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--week", choices=["tune", "validation"], default="tune")
    ap.add_argument("--workers", type=int, default=3)
    a = ap.parse_args()
    build(a.week, a.workers)
