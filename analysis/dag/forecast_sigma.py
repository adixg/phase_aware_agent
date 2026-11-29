"""How far off the time forecasts are on a log scale (sigma), overall and by situation.

    python -m analysis.dag.forecast_sigma

The scheduler's give-up policy needs a forecast of the time left whose log error has a standard deviation of about 0.3;
the online forecast it was tried with is calibrated but at about 1.6. This measures the same quantity for every time
forecast we have, and looks for situations, known when the forecast is made, where it is already small:

  sigma    standard deviation of ln(actual) - ln(forecast p50), both floored at 1 s
  rsigma   1.4826 x the median absolute deviation of the same: the sigma a normal error would have, robust to tails
  bias     median of the same: above 0 means the forecast is too low
  stated   median over rows of ln(p90 / p10) / 2.563: the sigma the forecast claims, reading it as log-normal

Groups are formed on the tuning week (Aug 9-15), including the decile edges of each forecast's stated spread and of its
median, and are reported unchanged on the validation week (Aug 16-22): a situation that looks sharp on the first week only
is chance. One group is the turn being the session's last, which is a label, not a feature: it says where the error
comes from, not when to trust a forecast.

It reads only the predicted-against-actual files (data/freeinference/predictions/<week>/: time_left_online.csv from
analysis/dag/combined_eval.py, time_left.csv and tool_duration.csv from analysis/dag/predictions_vs_actual.py), so it
fits and scores nothing. Writes data/freeinference/predictions/forecast_sigma.json and prints a summary.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import os

import numpy as np

ROOT = "data/freeinference/predictions"
OUT = os.path.join(ROOT, "forecast_sigma.json")
WEEKS = ("tune", "validation")
Z90 = 2.5631                     # p90 - p10 of a standard normal
TARGET_SIGMA = 0.3               # what the give-up policy needs, from the scheduling simulator
MIN_ROWS = 200                   # smallest group listed in the summary


def _turn(r: dict) -> str:
    t = int(r["turn"])
    return "0" if t == 0 else "1" if t == 1 else "2-4" if t < 5 else "5+"


def _cut(v: float, edges: list[float], labels: list[str]) -> str:
    return labels[sum(v >= e for e in edges)]


# per file: the actual column, the suffix of the percentile columns, the forecasts in it (column prefixes) and the groups
FILES = {
    "time_left_online": {
        "about": "time left in the session, at each request's admission (event A)",
        "actual": "actual_s", "suffix": "_s",
        "forecasts": {"comb": "combined forecast", "p3": "predictor 3 alone", "hist": "history baseline"},
        "groups": {
            "step": lambda r: r["step"],
            "turn": _turn,
            "user history": lambda r: "yes" if r["user_mean_session_s"] else "no",
            "harness": lambda r: r["harness"],
            "previous tool": lambda r: r["prev1_tool"] or "(none)",
            "turn x history": lambda r: _turn(r) + ("/history" if r["user_mean_session_s"] else "/none"),
            "LABEL last turn": lambda r: "last" if float(r["actual_later_turns_s"]) == 0 else "not last",
        },
    },
    "time_left": {
        "about": "time left in the session, at each user turn's start",
        "actual": "rem_path_s_actual", "suffix": "",
        "forecasts": {"rem_path_s_model": "predictor 3", "rem_path_s_base": "turn-index table"},
        "groups": {
            "turn": lambda r: r["turn"],
            "user sessions": lambda r: _cut(int(r["user_sessions"] or 0), [1, 5, 20, 100], ["0", "1-4", "5-19", "20-99", "100+"]),
            "harness": lambda r: r["harness"],
            "previous turn requests": lambda r: "(turn 0)" if not r["previous_turn_requests"] else
                _cut(float(r["previous_turn_requests"]), [3, 10, 30], ["1-2", "3-9", "10-29", "30+"]),
        },
    },
    "tool_duration": {
        "about": "a tool round's time, at the response's completion (event R)",
        "actual": "actual_s", "suffix": "_s",
        "forecasts": {"model": "predictor 2", "base": "category table"},
        "groups": {
            "tool": lambda r: r["tool"],
            "step": lambda r: r["step"],
            "harness": lambda r: r["harness"],
            "same tool seen before": lambda r: "yes" if r["same_tool_last_s"] else "no",
        },
    },
}


def ln(x: str) -> float:
    return math.log(max(float(x), 1.0))


def log_errors(rows: list[dict], actual: str, col) -> tuple[np.ndarray, np.ndarray]:
    """ln(actual) - ln(p50), and the stated sigma, per row. `col(q)` names the column of percentile q."""
    err = np.array([ln(r[actual]) - ln(r[col("p50")]) for r in rows])
    stated = np.array([(ln(r[col("p90")]) - ln(r[col("p10")])) / Z90 for r in rows])
    return err, stated


def summary(err: np.ndarray, stated: np.ndarray) -> dict | None:
    if len(err) < 2:
        return None
    return {"n": int(len(err)), "sigma": float(err.std()), "rsigma": float(1.4826 * np.median(np.abs(err - np.median(err)))),
            "bias": float(np.median(err)), "stated": float(np.median(stated))}


def decile_edges(values: np.ndarray) -> np.ndarray:
    return np.quantile(values, np.linspace(0.1, 0.9, 9))


def measure(rows: dict[str, list[dict]], actual: str, col, groups: dict) -> dict:
    """{week: {group: {value: summary}}}, with the two decile groups' edges taken from the tuning week."""
    tune_err, tune_stated = log_errors(rows["tune"], actual, col)
    tune_median = np.array([ln(r[col("p50")]) for r in rows["tune"]])
    edges = {"stated spread decile": decile_edges(tune_stated), "forecast median decile": decile_edges(tune_median)}
    out = {}
    for week, rs in rows.items():
        err, stated = log_errors(rs, actual, col)
        median = np.array([ln(r[col("p50")]) for r in rs])
        keys = {"all": ["all"] * len(rs)}
        keys.update({g: [str(fn(r)) for r in rs] for g, fn in groups.items()})
        keys["stated spread decile"] = [str(int(np.searchsorted(edges["stated spread decile"], s, side="right")) + 1) for s in stated]
        keys["forecast median decile"] = [str(int(np.searchsorted(edges["forecast median decile"], m, side="right")) + 1) for m in median]
        out[week] = {}
        for g, ks in keys.items():
            ks = np.array(ks)
            out[week][g] = {k: summary(err[ks == k], stated[ks == k]) for k in sorted(set(ks), key=_order)}
    return out


def _order(k: str):
    return (0, int(k), "") if k.isdigit() else (1, 0, k)


def run(root: str = ROOT) -> dict:
    result = {"definitions": {"sigma": "sd of ln(actual) - ln(p50), floors 1 s", "rsigma": "1.4826 x MAD of the same",
                              "bias": "median of the same", "stated": "median of ln(p90/p10) / 2.563"},
              "target_sigma": TARGET_SIGMA, "groups_formed_on": "tune", "forecasts": {}}
    for name, spec in FILES.items():
        rows = {w: list(csv.DictReader(open(os.path.join(root, w, f"{name}.csv")))) for w in WEEKS}
        for prefix, label in spec["forecasts"].items():
            col = lambda q, p=prefix, s=spec["suffix"]: f"{p}_{q}{s}"
            result["forecasts"][f"{name}:{prefix}"] = {"file": name, "about": spec["about"], "forecast": label,
                                                       **measure(rows, spec["actual"], col, spec["groups"])}
    return result


def report(result: dict) -> None:
    for key, f in result["forecasts"].items():
        t, v = f["tune"], f["validation"]
        a, av = t["all"]["all"], v["all"]["all"]
        print(f"\n{f['forecast']}: {f['about']} ({f['file']}.csv)")
        print(f"  all            sigma {a['sigma']:.2f} on Aug 9-15, {av['sigma']:.2f} on Aug 16-22; states {a['stated']:.2f}")
        for g in ("stated spread decile",):
            print(f"  {g}, tightest to widest:")
            for week, cells in (("Aug 9-15  ", t[g]), ("Aug 16-22 ", v[g])):
                print("    " + week + " ".join(f"{s['sigma']:.2f}" for s in cells.values() if s))
        cells = sorted((s["sigma"], g, k) for g, c in t.items() if g != "all" for k, s in c.items() if s and s["n"] >= MIN_ROWS)
        print(f"  lowest sigma on Aug 9-15 (groups of {MIN_ROWS}+ rows), and the same group on Aug 16-22:")
        for sg, g, k in cells[:5]:
            sv = v[g].get(k)
            print(f"    {g + ' = ' + k:40} {sg:.2f}  ->  " + (f"{sv['sigma']:.2f}" if sv else "absent"))
    print(f"\nThe give-up policy needs about {TARGET_SIGMA}.")


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--root", default=ROOT, help="folder holding tune/ and validation/ predicted-against-actual files")
    ap.add_argument("--out", default=OUT)
    args = ap.parse_args()
    result = run(args.root)
    json.dump(result, open(args.out, "w"), indent=1)
    report(result)
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
