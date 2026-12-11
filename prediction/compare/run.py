"""Tune, validate and rank models under prediction/compare/protocol.py.

    python -m prediction.compare.run --model softmax_next_tool --tune        # try each setting of its grid on Aug 16-22
    python -m prediction.compare.run --model softmax_next_tool --validate    # refit on May 17 - Aug 22, score Aug 23 - Sep 1, once
    python -m prediction.compare.run --leaderboard                            # rebuild results/leaderboard.csv and print it

A model is a config, prediction/compare/configs/<name>.json: {"task", "kind", "role", "grid": [settings, ...], "notes"}.
The config must be committed before --tune or --validate, so its grid is on record before any score is seen. --validate
also scores the task's baseline and reference on the same rows and compares the model with both: relative reduction of
the primary metric averaged over the decision steps, with a paired bootstrap over sessions.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import time

import numpy as np

from prediction.compare import metrics as M
from prediction.compare import protocol as P
from prediction.compare import tasks as T
from prediction.compare.models import KINDS
from prediction.predictor.tool_baseline import CLASSES

BASELINE = {"next_tool": "prev_tool_table", "tool_duration": "category_table", "time_left": "turn_index_table"}
REFERENCE = {"next_tool": "table_next_tool", "tool_duration": "table_duration", "time_left": "table_time_left"}


def config(name: str) -> dict:
    path = os.path.join(P.CONFIGS, f"{name}.json")
    if not os.path.exists(path):
        raise SystemExit(f"no config {path}")
    c = json.load(open(path))
    c["name"], c["path"] = name, path
    if c["kind"] not in KINDS:
        raise SystemExit(f"unknown kind {c['kind']!r}: register it in prediction/compare/models/__init__.py")
    if not 1 <= len(c["grid"]) <= P.MAX_GRID:
        raise SystemExit(f"a grid holds 1 to {P.MAX_GRID} settings; {name} has {len(c['grid'])}")
    return c


def build(c: dict, settings: dict):
    model = KINDS[c["kind"]](**settings)
    if model.task != c["task"]:
        raise SystemExit(f"{c['name']}: kind {c['kind']} is for {model.task}, the config says {c['task']}")
    return model


def score(task: str, model, rows) -> dict:
    """Per-row scores for the scored rows."""
    y = [T.actual(task, r) for r in rows]
    if task == "next_tool":
        probs = model.proba(rows)
        s = M.next_tool(probs, np.array(y))
        s["_probs"] = probs
        return s
    pts = model.points(rows)
    s = M.time(pts, y)
    s["_points"] = pts
    return s


def per_step(task, rows, s, metric) -> dict:
    steps = np.array([T.step_of(task, r) for r in rows])
    return {t: float(s[metric][steps == t].mean()) for t in P.STEPS[task] if (steps == t).any()}


def primary(task, rows, s) -> float:
    """The primary metric averaged over the decision steps (each step weighs the same)."""
    return float(np.mean(list(per_step(task, rows, s, P.PRIMARY[task]).values())))


def compare(task, rows, a: dict, b: dict, seed=0) -> dict:
    """Relative reduction of the primary metric of a over b, averaged over steps, with a paired bootstrap over sessions."""
    metric = P.PRIMARY[task]
    sessions = sorted({r["session"] for r in rows})
    index = {s: i for i, s in enumerate(sessions)}
    ids = np.array([index[r["session"]] for r in rows])
    steps = np.array([T.step_of(task, r) for r in rows])
    per = []
    for t in P.STEPS[task]:
        m = steps == t
        if m.any():
            per.append((np.bincount(ids[m], a[metric][m], len(sessions)), np.bincount(ids[m], b[metric][m], len(sessions)),
                        np.bincount(ids[m], minlength=len(sessions)).astype(float)))
    point = float(np.mean([1 - sa.sum() / sb.sum() for sa, sb, _ in per]))
    rng = np.random.default_rng(seed)
    boot = []
    for _ in range(P.BOOTSTRAP):
        w = rng.multinomial(len(sessions), np.full(len(sessions), 1 / len(sessions))).astype(float)
        boot.append(np.mean([1 - (w @ sa) / (w @ sb) for sa, sb, c in per if w @ c > 0]))
    lo, hi = np.percentile(boot, [2.5, 97.5])
    return {"reduction": point, "ci": [float(lo), float(hi)]}


def summary(task, rows, s) -> dict:
    out = {"rows": len(rows), "primary": primary(task, rows, s)}
    if task == "next_tool":
        probs = s["_probs"]
        top_p = probs.max(axis=1)
        out.update({k: float(np.mean(list(per_step(task, rows, s, k).values()))) for k in ("brier", "logloss", "top1", "top3")})
        out["calibration_error_top1"] = M.calibration_error(top_p, s["top1"])
    else:
        out.update({k: float(np.mean(list(per_step(task, rows, s, k).values()))) for k in ("crps", "ae_median")})
        out.update({k: float(s[k].mean()) for k in ("below_p10", "below_p50", "below_p90")})
    return out


def write_rows(task, name, rows, s) -> str:
    os.makedirs(os.path.join(P.ROWS_OUT, task), exist_ok=True)
    path = os.path.join(P.ROWS_OUT, task, f"{name}.csv")
    with open(path, "w", newline="") as fh:
        w = csv.writer(fh)
        if task == "next_tool":
            w.writerow(["session", "day", "turn", "step", "actual", "top1", "top1_p", "p_actual", "brier", "logloss", "top1_correct", "top3_correct"]
                       + [f"p_{c.lstrip('*').replace('/', '_').replace(' ', '_')}" for c in CLASSES])
            for i, r in enumerate(rows):
                p = s["_probs"][i]
                t1 = int(p.argmax())
                w.writerow([*T.key(task, r), CLASSES[T.actual(task, r)], CLASSES[t1], round(float(p[t1]), 5), round(float(s["p_actual"][i]), 5),
                            round(float(s["brier"][i]), 5), round(float(s["logloss"][i]), 5), int(s["top1"][i]), int(s["top3"][i])]
                           + [round(float(x), 5) for x in p])
        else:
            w.writerow(["session", "day", "turn", "step"][: len(T.key(task, rows[0]))] + ["actual_s", "mean_s", "p10_s", "p50_s", "p90_s", "crps_s", "ae_median_s"])
            for i, r in enumerate(rows):
                x = np.sort(s["_points"][i])
                p10, p50, p90 = np.quantile(x, (0.1, 0.5, 0.9), method="inverted_cdf")
                w.writerow([*T.key(task, r), round(T.actual(task, r), 3), round(float(x.mean()), 3), round(float(p10), 3), round(float(p50), 3),
                            round(float(p90), 3), round(float(s["crps"][i]), 4), round(float(s["ae_median"][i]), 4)])
    return path


def tune(name: str) -> None:
    c = config(name)
    if not P.committed(c["path"]):
        raise SystemExit(f"commit {os.path.relpath(c['path'])} first: the grid goes on record before any score is seen")
    task, t0 = c["task"], time.time()
    rows = T.load(task, P.FIT_DAYS + P.TUNE_DAYS)
    fit, tune_rows = T.split(rows, P.FIT_DAYS), T.scored(task, T.split(rows, P.TUNE_DAYS))
    del rows
    print(f"{name} ({task}): fit {len(fit):,} rows, tuning {len(tune_rows):,} scored rows")
    tried = []
    for settings in c["grid"]:
        model = build(c, settings)
        model.fit(fit)
        v = primary(task, tune_rows, score(task, model, tune_rows))
        tried.append({"settings": settings, P.PRIMARY[task]: v})
        print(f"  {json.dumps(settings):60} {P.PRIMARY[task]} {v:.4f}   ({time.time() - t0:.0f} s)", flush=True)
    best = min(tried, key=lambda x: x[P.PRIMARY[task]])
    os.makedirs(os.path.join(P.RESULTS, task), exist_ok=True)
    json.dump({"model": name, "task": task, "tuned_on": [P.TUNE_DAYS[0], P.TUNE_DAYS[-1]], "tried": tried, "chosen": best["settings"],
               "commit": P.head()}, open(os.path.join(P.RESULTS, task, f"{name}.tune.json"), "w"), indent=1)
    print(f"  -> chosen {json.dumps(best['settings'])}")


def validate(name: str, diagnostics=None) -> None:
    c = config(name)
    task = c["task"]
    if not P.committed(c["path"]):
        raise SystemExit(f"commit {os.path.relpath(c['path'])} first")
    done = os.path.join(P.RESULTS, task, f"{name}.json")
    if os.path.exists(done):
        raise SystemExit(f"{name} was validated already ({os.path.relpath(done)}); the validation week is read once per model")
    tuned = os.path.join(P.RESULTS, task, f"{name}.tune.json")
    if len(c["grid"]) > 1 and not os.path.exists(tuned):
        raise SystemExit(f"{name} has {len(c['grid'])} settings: run --tune first")
    settings = json.load(open(tuned))["chosen"] if len(c["grid"]) > 1 else c["grid"][0]
    t0 = time.time()
    rows = T.load(task, P.FIT_DAYS + P.TUNE_DAYS + P.VALIDATION_DAYS)
    train, val = T.split(rows, P.FIT_DAYS + P.TUNE_DAYS), T.scored(task, T.split(rows, P.VALIDATION_DAYS))
    del rows
    print(f"{name} ({task}): refit on {len(train):,} rows, score {len(val):,} rows of {P.VALIDATION_DAYS[0]} to {P.VALIDATION_DAYS[-1]}")
    scores = {}
    for other in dict.fromkeys([name, BASELINE[task], REFERENCE[task]]):
        oc = config(other)
        os_ = settings if other == name else oc["grid"][0]
        m = build(oc, os_)
        m.fit(train)
        scores[other] = score(task, m, val)
        print(f"  {other:22} {P.PRIMARY[task]} {primary(task, val, scores[other]):.4f}   ({time.time() - t0:.0f} s)", flush=True)
    result = {"model": name, "task": task, "role": c.get("role", "challenger"), "settings": settings,
              "validated_on": [P.VALIDATION_DAYS[0], P.VALIDATION_DAYS[-1]], "commit": P.head(), "summary": summary(task, val, scores[name]),
              "scored_alongside": {o: primary(task, val, s) for o, s in scores.items() if o != name}}
    for label, other in (("vs_baseline", BASELINE[task]), ("vs_reference", REFERENCE[task])):
        if other != name:
            result[label] = {"against": other, **compare(task, val, scores[name], scores[other])}
            r = result[label]
            print(f"  {name} vs {other}: {P.PRIMARY[task]} {100 * r['reduction']:+.1f}% (95% CI {100 * r['ci'][0]:+.1f}, {100 * r['ci'][1]:+.1f})")
    result["rows_file"] = write_rows(task, name, val, scores[name])
    os.makedirs(os.path.dirname(done), exist_ok=True)
    json.dump(result, open(done, "w"), indent=1)
    print(f"  per-row file {result['rows_file']}; result {os.path.relpath(done)}")
    if diagnostics:
        from prediction.compare.time_left_report import export

        export(diagnostics, name, train, val, scores, result)
    leaderboard()


def leaderboard() -> str:
    rows = []
    for task in T.TASKS:
        folder = os.path.join(P.RESULTS, task)
        if not os.path.isdir(folder):
            continue
        for f in sorted(os.listdir(folder)):
            if f.endswith(".json") and not f.endswith(".tune.json"):
                rows.append(json.load(open(os.path.join(folder, f))))
    path = os.path.join(P.RESULTS, "leaderboard.csv")
    os.makedirs(P.RESULTS, exist_ok=True)
    fields = ["task", "model", "role", "primary_metric", "primary", "vs_baseline", "vs_baseline_ci", "vs_reference", "vs_reference_ci",
              "brier", "logloss", "top1", "top3", "crps", "ae_median", "below_p10", "below_p50", "below_p90", "rows", "settings", "commit"]
    with open(path, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=fields)
        w.writeheader()
        for r in sorted(rows, key=lambda r: (r["task"], r["summary"]["primary"])):
            s = r["summary"]
            line = {"task": r["task"], "model": r["model"], "role": r["role"], "primary_metric": P.PRIMARY[r["task"]],
                    "primary": round(s["primary"], 5), "rows": s["rows"], "settings": json.dumps(r["settings"]), "commit": r["commit"]}
            for label in ("vs_baseline", "vs_reference"):
                if label in r:
                    line[label] = f"{100 * r[label]['reduction']:+.2f}%"
                    line[f"{label}_ci"] = f"{100 * r[label]['ci'][0]:+.2f} to {100 * r[label]['ci'][1]:+.2f}"
            line.update({k: round(v, 5) for k, v in s.items() if k in fields and k not in ("primary", "rows")})
            w.writerow(line)
    for line in open(path):
        print("  " + line.rstrip())
    return path


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--model", help="a config name in prediction/compare/configs")
    ap.add_argument("--time-left-diagnostics", help="existing directory for time-left validation diagnostics")
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--tune", action="store_true")
    g.add_argument("--validate", action="store_true")
    g.add_argument("--leaderboard", action="store_true")
    a = ap.parse_args()
    if a.time_left_diagnostics and (
        not a.validate or not a.model or config(a.model)["task"] != "time_left"
        or not os.path.isdir(a.time_left_diagnostics)
    ):
        ap.error("--time-left-diagnostics needs time_left validation and an existing directory")
    if a.leaderboard:
        leaderboard()
    elif not a.model:
        ap.error("--tune and --validate need --model")
    else:
        tune(a.model) if a.tune else validate(a.model, a.time_left_diagnostics)
