"""Score the online combined time-left predictor under the rules in combined_gates.py, row by row.

    python -m analysis.dag.combined_eval --week tune          # Aug 9-15, models fitted on May 17 - Aug 8 (inspection only)
    python -m analysis.dag.combined_eval --week validation    # Aug 16-22, fitted on May 17 - Aug 15: the gated read, once

Writes data/freeinference/predictions/<week>/time_left_online.csv, one row per scored request: the actual time left
beside each variant's forecast (mean, 10th, 50th and 90th percentiles, the two cdf columns, the CRPS), as the other
predicted-against-actual files do. Prints the per-step scores and calibration, and on the validation week the verdict.
"""

from __future__ import annotations

import argparse
import csv
import json
import multiprocessing as mp
import os
import random
import time
from collections import defaultdict

import numpy as np

from analysis.dag import combined_gates as G
from analysis.replay import timeleft_sidecar as T

VARIANTS = ("comb", "p3", "hist")
OUT = "data/freeinference/predictions"
DONE = "data/freeinference/combined/validation_done.json"


def crps_samples(x: np.ndarray, y: float) -> float:
    """CRPS of the equal-weight distribution on the points x: E|X - y| - E|X - X'| / 2."""
    x = np.sort(x)
    n = len(x)
    i = np.arange(1, n + 1)
    return float(np.abs(x - y).mean() - np.sum((2 * i - n - 1) * x) / n ** 2)


def stats(points: np.ndarray, y: float) -> dict:
    x = np.sort(points)
    p10, p50, p90 = np.quantile(x, (0.1, 0.5, 0.9), method="inverted_cdf")
    return {"mean": float(x.mean()), "p10": float(p10), "p50": float(p50), "p90": float(p90),
            "cdf_below_actual": float(np.searchsorted(x, y, "left") / len(x)),
            "cdf_at_actual": float(np.searchsorted(x, y, "right") / len(x)), "crps": crps_samples(x, y)}


def score_chunk(chunk):
    idx, rows = chunk
    rng = random.Random(2000 + idx)
    out = []
    for row in rows:
        turn_row = T._G["turns"].get((row["session"], row["turn"]))
        later = turn_row["fut_path_s"] if turn_row else 0.0
        actual = row["rem_path_s"] + later
        got = {v: stats(T.totals(rest, future), actual) for v, (rest, future, _) in T.parts(row, rng).items()}
        out.append((row, actual, later, turn_row["user_mean_path_s"] if turn_row else None, got))
    return out


def gate(results, a: str, b: str, steps=G.GATE_STEPS, draws=G.BOOTSTRAP, seed=0) -> dict:
    """Mean over steps of the relative CRPS reduction of a over b, with a paired bootstrap over sessions."""
    sessions = sorted({r[0]["session"] for r in results})
    index = {s: i for i, s in enumerate(sessions)}
    per = {}
    for t in steps:
        rs = [r for r in results if r[0]["step"] == t]
        if not rs:
            continue
        ids = np.array([index[r[0]["session"]] for r in rs])
        ca, cb = np.array([r[4][a]["crps"] for r in rs]), np.array([r[4][b]["crps"] for r in rs])
        per[t] = {"n": len(rs), "a": float(ca.mean()), "b": float(cb.mean()), "sa": np.bincount(ids, ca, len(sessions)),
                  "sb": np.bincount(ids, cb, len(sessions)), "c": np.bincount(ids, minlength=len(sessions)).astype(float)}
    point = float(np.mean([1 - v["a"] / v["b"] for v in per.values()]))
    rng = np.random.default_rng(seed)
    boot = []
    for _ in range(draws):
        w = rng.multinomial(len(sessions), np.full(len(sessions), 1 / len(sessions))).astype(float)
        boot.append(np.mean([1 - (w @ v["sa"]) / (w @ v["sb"]) for v in per.values() if w @ v["c"] > 0]))
    lo, hi = np.percentile(boot, [2.5, 97.5])
    return {"reduction": point, "ci": [float(lo), float(hi)], "steps": {t: {k: v[k] for k in ("n", "a", "b")} for t, v in per.items()}}


def write(path: str, results) -> None:
    names = ("mean", "p10", "p50", "p90", "cdf_below_actual", "cdf_at_actual", "crps")
    header = ["session", "day", "turn", "step", "harness", "prev1_tool", "user_mean_session_s", "actual_s",
              "actual_rest_of_turn_s", "actual_later_turns_s"]
    header += [f"{v}_{n}{'_s' if n in ('mean', 'p10', 'p50', 'p90', 'crps') else ''}" for v in VARIANTS for n in names]
    with open(path, "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(header)
        for row, actual, later, hist_s, got in results:
            line = [row["session"], row["day"], row["turn"], row["step"], row["harness"], (row["prev"][0] or "").lstrip("*"),
                    "" if hist_s is None else round(hist_s, 1), round(actual, 2), round(row["rem_path_s"], 2), round(later, 2)]
            for v in VARIANTS:
                line += [round(got[v][n], 5) if "cdf" in n else round(got[v][n], 2) for n in names]
            w.writerow(line)
    print(f"  {path}: {len(results):,} rows, {len(header)} columns")


def summary(results) -> None:
    print(f"\n  {'step':>4} {'rows':>6} | " + " | ".join(f"{v:>4} CRPS  below p10/p50/p90" for v in VARIANTS))
    for t in G.GATE_STEPS:
        rs = [r for r in results if r[0]["step"] == t]
        cells = []
        for v in VARIANTS:
            c = np.mean([r[4][v]["crps"] for r in rs])
            below = [np.mean([r[1] < r[4][v][q] for r in rs]) for q in ("p10", "p50", "p90")]
            cells.append(f"{c:>9,.0f} s {100 * below[0]:>4.0f}/{100 * below[1]:.0f}/{100 * below[2]:.0f}%")
        print(f"  {t:>4} {len(rs):>6,} | " + " | ".join(cells))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--week", choices=["tune", "validation"], default="tune")
    ap.add_argument("--workers", type=int, default=3)
    args = ap.parse_args()
    if args.week == "validation" and os.path.exists(DONE):
        raise SystemExit("the validation week was read already for the combined predictor; it is read once")
    t0 = time.time()
    train_days, test_days = T.windows(args.week)
    print(f"week {args.week}: scoring {test_days[0]} to {test_days[-1]}, models fitted on {train_days[0]} to {train_days[-1]}", flush=True)
    rows = [r for r in T.setup(train_days, test_days) if r["step"] in G.GATE_STEPS]
    by_session = defaultdict(list)
    for r in rows:
        by_session[r["session"]].append(r)
    sessions = list(by_session.values())
    n_chunks = args.workers * 8
    chunks = [(i, [r for s in sessions[i::n_chunks] for r in s]) for i in range(n_chunks)]
    with mp.get_context("fork").Pool(args.workers) as pool:
        results = [x for part in pool.map(score_chunk, chunks) for x in part]
    os.makedirs(os.path.join(OUT, args.week), exist_ok=True)
    write(os.path.join(OUT, args.week, "time_left_online.csv"), results)
    summary(results)
    report = {}
    for a, b, label in (("comb", "hist", "comb over hist (gated)"), ("comb", "p3", "comb over p3: what predictors 1 and 2 add"),
                        ("p3", "hist", "p3 over hist: what predictor 3 adds")):
        res = gate(results, a, b)
        report[f"{a}_vs_{b}"] = res
        print(f"\n  {label}: relative CRPS reduction {100 * res['reduction']:+.1f}% (95% CI {100 * res['ci'][0]:+.1f}, {100 * res['ci'][1]:+.1f})")
        for t, v in res["steps"].items():
            print(f"      step {t:<3} n={v['n']:<6} {b} {v['b']:,.0f} s  {a} {v['a']:,.0f} s  ({100 * (1 - v['a'] / v['b']):+.1f}%)")
    main_res = report["comb_vs_hist"]
    verdict = main_res["reduction"] >= G.OFFLINE_MIN and main_res["ci"][0] > 0
    print(f"\n  rule: comb at least {100 * G.OFFLINE_MIN:.0f}% better than hist, interval above 0 -> {'PASS' if verdict else 'FAIL'}"
          + ("" if args.week == "validation" else "   (tuning week: inspection only, decides nothing)"))
    if args.week == "validation":
        os.makedirs(os.path.dirname(DONE), exist_ok=True)
        json.dump({"pass": verdict, **report}, open(DONE, "w"), indent=1)
    print(f"  done in {time.time() - t0:.0f} s")


if __name__ == "__main__":
    main()
