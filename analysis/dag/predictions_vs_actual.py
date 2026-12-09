"""Predicted against actual, one row per scored decision: the three predictors, or any next-tool model of the comparison.

    python -m analysis.dag.predictions_vs_actual                      # predictors 1-3, the tuning week (Aug 9-15)
    python -m analysis.dag.predictions_vs_actual --week validation    # predictors 1-3, the validation week (Aug 16-22)
    python -m analysis.dag.predictions_vs_actual --all-steps          # every request or turn, not only the gated ones
    python -m analysis.dag.predictions_vs_actual --split compare --week validation                  # the trees, Aug 23 - Sep 1
    python -m analysis.dag.predictions_vs_actual --split compare --week validation --model softmax_next_tool

Two splits, each with its own weeks (do not mix numbers across them):

  --split 16w (default): predictors 1-3 as their own gates froze them (frozen.json under data/freeinference/tools16w,
     duration16w and session16w), each next to its baseline. tune = Aug 9-15, fitted on May 17 - Aug 8; validation =
     Aug 16-22, fitted on May 17 - Aug 15, exactly as the validation did. Writes data/freeinference/predictions/<week>/
     next_tool.csv, tool_duration.csv, time_left.csv and README.md.
  --split compare: one next-tool model of prediction/compare (--model, default the gradient-boosted trees) with the
     setting its tuning chose, next to predictor 1 (the reference) and the previous-tool baseline. tune = Aug 16-22,
     fitted on May 17 - Aug 15; validation = Aug 23 - Sep 1, fitted on May 17 - Aug 22, exactly as --validate did. The
     trees reuse data/freeinference/compare/next_tool/gbt_next_tool.joblib (prediction.compare.explain_gbt) when it
     exists and the fit window matches; otherwise they are refitted (about 5 minutes). Writes
     data/freeinference/predictions/compare/<week>/next_tool_<model>.csv and README.md.

--week fit (either split) scores the validation models on the very days they were fitted on: in-sample, so every score
flatters, the most flexible models' most of all. Read it only against the validation file, as the gap between how well a
model fits its training data and new data.

The validation weeks have already been read once for each of these models. These files add no new decision to them, but
nothing should be tuned on them. With --week validation (gated steps) the script checks that its per-step averages
equal the stored validation results and says so.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import re
from bisect import bisect_left, bisect_right

import numpy as np

from analysis.dag import duration_eval_16w as D
from analysis.dag import duration_gates_16w as G2
from analysis.dag import session_eval_16w as S
from analysis.dag import session_gates_16w as G3
from analysis.dag import splits, tool_eval
from analysis.dag import tool_gates_16w as G1
from analysis.dag.session_eval import load as load_sessions
from prediction.predictor.duration_baseline import DurationForecaster
from prediction.predictor.session_baseline import SessionTimeForecaster
from prediction.predictor.tool_baseline import CLASSES, CODE, END, ToolForecaster

ONLINE = "data/freeinference/dag_all/online_rows.csv.gz"
SESSIONS = "data/freeinference/dag_all/session_rows.csv.gz"
OUT = "data/freeinference/predictions"


def label(c: str) -> str:
    """A class as people read it: the trace's asterisks dropped, END called turn_ends."""
    return "turn_ends" if c == END else c.lstrip("*")


def column(c: str) -> str:
    return re.sub(r"[^0-9A-Za-z]+", "_", label(c)).strip("_")


def dist_stats(m, y) -> dict:
    """A forecast distribution (a Marginal) against the actual value y."""
    total = m.mass[-1]
    return {"mean": m.weighted_sum[-1] / total, "p10": m.quantile(0.1), "p50": m.quantile(0.5), "p90": m.quantile(0.9),
            "cdf_below_actual": m.mass[bisect_left(m.values, y)] / total, "cdf_at_actual": m.mass[bisect_right(m.values, y)] / total,
            "crps": m.crps(y)}


def frozen(folder: str) -> dict:
    return json.load(open(os.path.join("data/freeinference", folder, "frozen.json")))


def windows(week: str, split: str = "16w") -> tuple[tuple, tuple]:
    """(days the models are fitted on, days they are scored on)."""
    if split == "16w":
        fit, tune, val = splits.FIT_DAYS, splits.TUNE_DAYS, splits.VALIDATION_DAYS
    else:
        from prediction.compare import protocol
        fit, tune, val = protocol.FIT_DAYS, protocol.TUNE_DAYS, protocol.VALIDATION_DAYS
    if week == "tune":
        return fit, tune
    if week == "fit":
        return fit + tune, fit + tune          # the validation refit, scored on its own training days (in-sample)
    return fit + tune, val


def write(path: str, header: list[str], rows: list[list]) -> None:
    with open(path, "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(header)
        w.writerows(rows)
    print(f"  {path}: {len(rows):,} rows, {len(header)} columns")


def next_tool(out: str, week: str, all_steps: bool) -> dict:
    train_days, test_days = windows(week)
    c = frozen("tools16w")
    rows = tool_eval.load(ONLINE, train_days + test_days)
    train, test = [r for r in rows if r["day"] in set(train_days)], [r for r in rows if r["day"] in set(test_days)]
    del rows
    if not all_steps:
        test = [r for r in test if r["step"] in G1.GATE_STEPS]
    base = ToolForecaster(train, tool_eval.BASELINE, c["baseline_strength"])
    model = ToolForecaster(train, tuple(c["levels"]), c["strength"])
    header = ["session", "day", "turn", "step", "harness", "prev1_tool", "prev2_tool", "prev3_tool", "actual",
              "model_top1", "model_top1_p", "model_top2", "model_top2_p", "model_top3", "model_top3_p", "model_p_actual",
              "model_brier", "model_top1_correct", "base_top1", "base_top1_p", "base_p_actual", "base_brier", "base_top1_correct"]
    header += [f"model_p_{column(k)}" for k in CLASSES] + [f"base_p_{column(k)}" for k in CLASSES]
    body, per_step = [], {}
    for r in test:
        pm, pb, y = model.proba(r), base.proba(r), CODE[r["next_cat"]]
        onehot = np.zeros(len(CLASSES))
        onehot[y] = 1
        bm, bb = float(((pm - onehot) ** 2).sum()), float(((pb - onehot) ** 2).sum())
        top = np.argsort(-pm)[:3]
        t1 = int(pb.argmax())
        body.append([r["session"], r["day"], r["turn"], r["step"], r["harness"], *[label(r[k]) if r[k] else "" for k in ("prev1_cat", "prev2_cat", "prev3_cat")],
                     label(r["next_cat"]), *[v for i in top for v in (label(CLASSES[i]), round(float(pm[i]), 5))], round(float(pm[y]), 5),
                     round(bm, 5), int(top[0] == y), label(CLASSES[t1]), round(float(pb[t1]), 5), round(float(pb[y]), 5), round(bb, 5), int(t1 == y),
                     *[round(float(p), 5) for p in pm], *[round(float(p), 5) for p in pb]])
        per_step.setdefault(r["step"], []).append((bm, bb))
    write(os.path.join(out, "next_tool.csv"), header, body)
    return {t: {"model": float(np.mean([a for a, _ in v])), "base": float(np.mean([b for _, b in v])), "n": len(v)} for t, v in per_step.items()}


def top_cells(p: np.ndarray, y: int, top: int) -> tuple[list, float]:
    """The top guesses with their probabilities, the probability of the actual, Brier, and top-1 / top-3 hits."""
    onehot = np.zeros(len(CLASSES))
    onehot[y] = 1
    brier = float(((p - onehot) ** 2).sum())
    order = np.argsort(-p)
    cells = [v for i in order[:top] for v in (label(CLASSES[i]), round(float(p[i]), 5))]
    return cells + [round(float(p[y]), 5), round(brier, 5), int(order[0] == y), int(y in order[:3])], brier


SAVED = {"gbt_next_tool": "data/freeinference/compare/next_tool/gbt_next_tool.joblib"}


def compare_models(name: str, week: str, train_days: tuple):
    """The model, predictor 1 and the baseline of the comparison, fitted on train_days (the saved trees when they match)."""
    import joblib

    from prediction.compare import run as R
    from prediction.compare import tasks as T

    names = list(dict.fromkeys((name, R.REFERENCE["next_tool"], R.BASELINE["next_tool"])))
    saved = {n for n in names if n in SAVED and week in ("validation", "fit") and os.path.exists(SAVED[n])}
    train = T.load("next_tool", train_days) if set(names) - saved else None
    out = {}
    for n in names:
        if n in saved:
            out[n] = joblib.load(SAVED[n])
            print(f"  {n}: loaded {SAVED[n]}")
            continue
        c = R.config(n)
        if len(c["grid"]) == 1:
            settings = c["grid"][0]
        else:
            tuned = os.path.join(R.P.RESULTS, "next_tool", f"{n}.tune.json")
            if not os.path.exists(tuned):
                raise SystemExit(f"{n} has not been tuned yet (no {tuned})")
            settings = json.load(open(tuned))["chosen"]
        out[n] = R.build(c, settings)
        out[n].fit(train)
        print(f"  {n}: fitted on {len(train):,} requests", flush=True)
    return out[name], out[R.REFERENCE["next_tool"]], out[R.BASELINE["next_tool"]]


def next_tool_compare(out: str, week: str, all_steps: bool, name: str) -> dict:
    """A next-tool model of the comparison, next to predictor 1 (ref_*) and the previous-tool baseline (base_*)."""
    from prediction.compare import run as R
    from prediction.compare import tasks as T

    if R.config(name)["task"] != "next_tool":
        raise SystemExit(f"{name} is not a next_tool model")
    train_days, test_days = windows(week, "compare")
    model, ref, base = compare_models(name, week, train_days)
    test = T.load("next_tool", test_days)
    if not all_steps:
        test = T.scored("next_tool", test)
    pm, pr, pb = model.proba(test), ref.proba(test), base.proba(test)
    header = ["session", "day", "turn", "step", "harness", "prev1_tool", "prev2_tool", "prev3_tool", "actual"]
    header += [f"model_{k}" for k in ("top1", "top1_p", "top2", "top2_p", "top3", "top3_p", "p_actual", "brier", "top1_correct", "top3_correct")]
    for who in ("ref", "base"):
        header += [f"{who}_{k}" for k in ("top1", "top1_p", "p_actual", "brier", "top1_correct", "top3_correct")]
    header += [f"model_p_{column(k)}" for k in CLASSES] + [f"ref_p_{column(k)}" for k in CLASSES]
    body, per_step = [], {}
    for i, r in enumerate(test):
        y = CODE[r["next_cat"]]
        cm, bm = top_cells(pm[i], y, 3)
        cr, br = top_cells(pr[i], y, 1)
        cb, bb = top_cells(pb[i], y, 1)
        body.append([r["session"], r["day"], r["turn"], r["step"], r["harness"],
                     *[label(r[k]) if r[k] else "" for k in ("prev1_cat", "prev2_cat", "prev3_cat")], label(r["next_cat"]),
                     *cm, *cr, *cb, *[round(float(p), 5) for p in pm[i]], *[round(float(p), 5) for p in pr[i]]])
        per_step.setdefault(r["step"], []).append((bm, br))
    write(os.path.join(out, f"next_tool_{name}.csv"), header, body)
    return {t: {"model": float(np.mean([a for a, _ in v])), "base": float(np.mean([b for _, b in v])), "n": len(v)} for t, v in per_step.items()}


def tool_duration(out: str, week: str, all_steps: bool) -> dict:
    train_days, test_days = windows(week)
    c = frozen("duration16w")
    rows = D.load(ONLINE, train_days + test_days)
    train, test = [r for r in rows if r["day"] in set(train_days)], [r for r in rows if r["day"] in set(test_days)]
    del rows
    if not all_steps:
        test = [r for r in test if r["step"] in G2.GATE_STEPS]
    base = DurationForecaster(train, D.BASELINE, c["baseline_strength"])
    model = DurationForecaster(train, tuple(c["levels"]), c["strength"])
    names = ["mean_s", "p10_s", "p50_s", "p90_s", "cdf_below_actual", "cdf_at_actual", "crps_s"]
    header = ["session", "day", "step", "tool", "previous_tool", "tools_in_round", "previous_round_s", "same_tool_last_s", "harness", "actual_s"]
    header += [f"model_{n}" for n in names] + [f"base_{n}" for n in names]
    body, per_step = [], {}

    def cells(m, y):
        s = dist_stats(m, y)
        return [round(s[k] / 1000, 4) if k in ("mean", "p10", "p50", "p90", "crps") else round(s[k], 5) for k in ("mean", "p10", "p50", "p90", "cdf_below_actual", "cdf_at_actual", "crps")], s["crps"] / 1000

    for r in test:
        y = r["dur_ms"]
        cm, sm = cells(model.marginal(r), y)
        cb, sb = cells(base.marginal(r), y)
        body.append([r["session"], r["day"], r["step"], label(r["cat"]), label(r["cat2"]) if r["cat2"] else "", int(r["width"]) if r["width"] else "",
                     "" if r["prevdur"] is None else round(r["prevdur"], 3), "" if r["samecat"] is None else round(r["samecat"], 3),
                     r["harness"], round(y / 1000, 3), *cm, *cb])
        per_step.setdefault(r["step"], []).append((sm, sb))
    write(os.path.join(out, "tool_duration.csv"), header, body)
    return {t: {"model": float(np.mean([a for a, _ in v])), "base": float(np.mean([b for _, b in v])), "n": len(v)} for t, v in per_step.items()}


def time_left(out: str, week: str, all_steps: bool) -> dict:
    train_days, test_days = windows(week)
    c = frozen("session16w")
    rows = load_sessions(SESSIONS, train_days + test_days)
    train, test = [r for r in rows if r["day"] in set(train_days)], [r for r in rows if r["day"] in set(test_days)]
    del rows
    if not all_steps:
        test = [r for r in test if r["turn_idx"] in G3.GATE_TURNS]
    base = SessionTimeForecaster(train, (), c["baseline_strength"])
    model = SessionTimeForecaster(train, tuple(c["levels"]), c["strength"])
    names = ["mean", "p10", "p50", "p90", "cdf_below_actual", "cdf_at_actual", "crps"]
    header = ["session", "day", "turn", "harness", "user_mean_session_s", "user_mean_turns", "user_sessions", "previous_turn_requests", "first_prompt_tokens"]
    for target, unit in (("rem_path_s", "s"), ("rem_calls", "requests")):
        header += [f"{target}_actual"] + [f"{target}_model_{n}" for n in names] + [f"{target}_base_{n}" for n in names]
    body, per_turn = [], {}
    for r in test:
        line = [r["session"], r["day"], r["turn_idx"], r["harness"], "" if r["user_mean_path_s"] is None else round(r["user_mean_path_s"], 1),
                "" if r["user_mean_turns"] is None else round(r["user_mean_turns"], 2), int(r["user_sessions"] or 0),
                "" if r["prior_last_calls"] is None else int(r["prior_last_calls"]), int(r["first_prompt"] or 0)]
        for target in ("rem_path_s", "rem_calls"):
            y = model.value(r, target)
            sm, sb = dist_stats(model.marginal(r, target), y), dist_stats(base.marginal(r, target), y)
            line += [y] + [round(sm[k], 5) if "cdf" in k else round(sm[k], 3) for k in ("mean", "p10", "p50", "p90", "cdf_below_actual", "cdf_at_actual", "crps")]
            line += [round(sb[k], 5) if "cdf" in k else round(sb[k], 3) for k in ("mean", "p10", "p50", "p90", "cdf_below_actual", "cdf_at_actual", "crps")]
            if target == "rem_path_s":
                per_turn.setdefault(r["turn_idx"], []).append((sm["crps"], sb["crps"]))
        body.append(line)
    write(os.path.join(out, "time_left.csv"), header, body)
    return {t: {"model": float(np.mean([a for a, _ in v])), "base": float(np.mean([b for _, b in v])), "n": len(v)} for t, v in per_turn.items()}


README = """# Predicted against actual

One row per scored decision for each of the three predictors. Produced by `python -m analysis.dag.predictions_vs_actual`
(week: {week}, test days {first} to {last}). The models are fitted on {train} with the settings each froze; the baseline each
must beat is fitted the same way. {note}

Rows are the decision steps the pass rule scores ({steps}). Lower is better for Brier and CRPS.

## next_tool.csv: one row per request
Question: which tool will this response call? 17 classes: the 16 tool categories plus `turn_ends` (no tool, the turn ends).
* `session, day, turn, step, harness`: which request. `prev1_tool, prev2_tool, prev3_tool`: the previous rounds' first tools.
* `actual`: the first tool the response called, or `turn_ends`.
* `model_top1/2/3` and `model_top1_p/2_p/3_p`: the model's three most likely classes and their probabilities.
* `model_p_actual`: the probability the model gave to what happened. `model_brier`: sum over the 17 classes of the squared gap to the outcome (a uniform guess scores 0.941).
* `model_top1_correct`: 1 if its top class was the actual one.
* `base_*`: the same for the baseline (step, then the previous tool).
* `model_p_<class>` and `base_p_<class>`: the full probability for each of the 17 classes, so any other metric can be computed.

## tool_duration.csv: one row per round (a response that called a tool)
Question: how long will the tools of this response take? The round's time, from the response ending to the next request
starting, capped at 3,600 s. A round with several tools has one time.
* `tool, previous_tool, tools_in_round, previous_round_s, same_tool_last_s, harness`: what the forecast knew.
* `actual_s`: how long the round took.
* `model_mean_s, model_p10_s, model_p50_s, model_p90_s`: the forecast distribution (mean and 10th, 50th, 90th percentiles).
* `model_cdf_below_actual, model_cdf_at_actual`: the share of the forecast distribution strictly below, and at or below, the actual value. If the forecasts are calibrated, a value drawn uniformly between the two is uniform on 0 to 1 across rows.
* `model_crps_s`: the CRPS of this one forecast, in seconds. `base_*`: the same for the baseline (the tool category alone).

## time_left.csv: one row per user turn, at its start
Question: how much of its own time will the session still need (modelled GPU work plus the waits between requests, the
current turn included, user pauses excluded)? Turn 0 is the session's arrival.
* `session, day, turn, harness, user_mean_session_s, user_mean_turns, user_sessions, previous_turn_requests, first_prompt_tokens`: what the forecast knew.
* `rem_path_s_actual`: the seconds actually needed. `rem_path_s_model_*` and `rem_path_s_base_*`: mean, p10, p50, p90, the two cdf columns and the CRPS, in seconds. The baseline is the turn-index-only table.
* `rem_calls_*`: the same for the requests left (a secondary target).

## Reading them
* The model beats its baseline when its score column is lower on average, not on every row.
* The percentile columns let you check calibration: about 10% of actuals should fall below `p10`, 50% below `p50`, 90% below `p90`.
* The trace has no prompt text, so these forecasts use timing, token counts, tool categories, the harness and history only.
"""


README_COMPARE = """# Next tool: predicted against actual (model comparison)

Produced by `python -m analysis.dag.predictions_vs_actual --split compare --week {week}` (see its docstring). Test days
{first} to {last}; the models are fitted on {train}. {note} One file per model, `next_tool_<model>.csv`, one row per
request ({steps}).

These weeks are the comparison's (tune Aug 16-22, validation Aug 23 - Sep 1), not those of
`data/freeinference/predictions/tune` and `validation` (predictors 1-3 on Aug 9-15 and Aug 16-22): compare numbers
within one folder only.

Question: which tool will this request's response call? 17 classes: the 16 tool categories plus `turn_ends`.

* `session, day, turn, step, harness, prev1_tool, prev2_tool, prev3_tool`: which request, and the previous rounds' first tools.
* `actual`: the first tool the response called, or `turn_ends`.
* `model_*`: the model named in the file (e.g. `gbt_next_tool`, the gradient-boosted trees). `model_top1/2/3` and their
  `_p`: its three most likely classes and their probabilities; `model_p_actual`: the probability it gave to what
  happened; `model_brier`: sum over the 17 classes of the squared gap to the outcome (lower is better; a uniform guess
  scores 0.941); `model_top1_correct`, `model_top3_correct`: 1 if the actual was its top guess / among its top three.
* `ref_*`: the same for predictor 1 (the smoothed table on step, the previous three tools, harness and the turn's
  most-used tool), the model the comparison measures against.
* `base_*`: the same for the baseline (step and the previous tool).
* `model_p_<class>`, `ref_p_<class>`: the full probability of each class, so any other metric can be computed.

The model beats predictor 1 when `model_brier` is lower on average, not on every row. The comparison averages each
step's mean Brier over steps 3, 5, 10, 20 (prediction/compare/protocol.py).
"""

NOTES = {
    "validation": "This is the validation week: each model has been scored on it once already; please do not tune on it.",
    "tune": "This is the tuning week, the one the settings were chosen on, so the model's scores here are slightly flattering.",
    "fit": "IN-SAMPLE: these are the days the models were fitted on, so every score flatters them (the most flexible "
           "models most). Read it only against the validation file, as the gap between training data and new data.",
}


def check(name: str, got: dict, split: str, model: str) -> None:
    """Per-step averages of a validation file against the stored validation result."""
    if split == "compare":
        done = os.path.join("prediction/compare/results/next_tool", f"{model}.json")
        if not os.path.exists(done):
            print(f"  (no {done}, so {model} was not checked against a stored result)")
            return
        stored = json.load(open(done))["summary"]["brier"]
        mean = float(np.mean([v["model"] for v in got.values()]))
        print(f"  check next_tool_{model}: step-averaged Brier {mean:.5f}, stored validation result {stored:.5f} "
              f"({'equal' if abs(mean - stored) < 1e-4 else 'DIFFERENT: this is not the model that was validated'})")
        return
    folder = {"next_tool": "tools16w", "tool_duration": "duration16w", "time_left": "session16w"}[name]
    done = os.path.join("data/freeinference", folder, "validation_done.json")
    if not os.path.exists(done):
        print(f"  (no {done} here, so {name} was not checked against reported scores)")
        return
    stored = json.load(open(done))
    stored = stored["rem_path_s"]["turns"] if name == "time_left" else stored["steps"]
    worst = 0.0
    for t, v in got.items():
        s = stored[str(t)]
        sm, sb = (s["model"]["brier"], s["base"]["brier"]) if name == "next_tool" else (s["model"], s["base"])
        worst = max(worst, abs(v["model"] - sm), abs(v["base"] - sb))
        assert v["n"] == s["n"], (name, t, v["n"], s["n"])
    print(f"  check {name}: per-step averages equal the reported validation scores (largest difference {worst:.2e})")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--split", choices=["16w", "compare"], default="16w",
                    help="16w: predictors 1-3 on their own weeks; compare: a next-tool model of prediction/compare")
    ap.add_argument("--week", choices=["tune", "validation", "fit"], default="tune")
    ap.add_argument("--model", default=None, help="with --split compare: a next_tool config (default gbt_next_tool)")
    ap.add_argument("--all-steps", action="store_true", help="every request or turn, not only the gated decision steps")
    ap.add_argument("--only", choices=["next_tool", "tool_duration", "time_left"], default=None)
    args = ap.parse_args()
    if args.split == "16w" and args.model:
        ap.error("--model needs --split compare (the 16-week files use the predictors' frozen settings)")
    if args.split == "compare" and args.only not in (None, "next_tool"):
        ap.error("--split compare covers next_tool only so far")
    train_days, test_days = windows(args.week, args.split)
    out = os.path.join(OUT, args.week) if args.split == "16w" else os.path.join(OUT, "compare", args.week)
    os.makedirs(out, exist_ok=True)
    if args.week == "validation":
        print("WARNING: this is the validation week. Each model has already been scored on it once; do not tune on these rows.")
    if args.week == "fit":
        print("NOTE: in-sample. These are the models' own training days; every score flatters them.")
    print(f"split {args.split}, week {args.week}: test {test_days[0]} to {test_days[-1]}, models fitted on {train_days[0]} to {train_days[-1]}")
    note = NOTES[args.week]
    if args.split == "compare":
        model = args.model or "gbt_next_tool"
        got = next_tool_compare(out, args.week, args.all_steps, model)
        open(os.path.join(out, "README.md"), "w").write(README_COMPARE.format(
            week=args.week, first=test_days[0], last=test_days[-1], train=f"{train_days[0]} to {train_days[-1]}", note=note,
            steps="steps 3, 5, 10, 20" if not args.all_steps else "every step"))
        if args.week == "validation" and not args.all_steps:
            check("next_tool", got, "compare", model)
        return
    runs = {"next_tool": next_tool, "tool_duration": tool_duration, "time_left": time_left}
    got = {name: fn(out, args.week, args.all_steps) for name, fn in runs.items() if args.only in (None, name)}
    steps = "steps 3, 5, 10, 20 / steps 1, 2, 5, 10, 20 / turns 0, 1, 2, 5" if not args.all_steps else "every step and turn"
    if args.week == "validation":
        note = NOTES["validation"].replace("once already;", "once already (see validation_done.json);")
    open(os.path.join(out, "README.md"), "w").write(README.format(
        week=args.week, first=test_days[0], last=test_days[-1], train=f"{train_days[0]} to {train_days[-1]}", note=note, steps=steps))
    if args.week == "validation" and not args.all_steps:
        for name, v in got.items():
            check(name, v, "16w", "")


if __name__ == "__main__":
    main()
