"""Look inside a validated gradient-boosted trees model: gbt_next_tool (default) or gbt_duration.

    python -m prediction.compare.explain_gbt                        # the next-tool trees
    python -m prediction.compare.explain_gbt --model gbt_duration   # the tool-duration trees

1. Refits the validated setting on May 17 - Aug 22 (as --validate did), saves it with joblib, and summarises it: rounds,
   trees, how often and how profitably each feature is split on (and, for the next tool, the top levels of a few trees).
2. Refits the same setting on May 17 - Aug 15 (as --tune did) and measures shuffle importance on Aug 16 - 22, which
   that model never saw: how much the step-averaged primary score (Brier, or CRPS in seconds) rises when one feature's
   column is shuffled across rows.
3. For the tool duration only, also on Aug 16 - 22: the per-row CRPS of the trees, predictor 2 and the category table,
   all fitted on May 17 - Aug 15, with each row's tool category, so the gain can be broken down by tool.
The validation week (Aug 23 - Sep 1) is not read.

Writes data/freeinference/compare/<task>/<model>.joblib and <model>_internals.json next to it (and, for the duration,
<model>_tune_rows.csv).
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import time

import joblib
import numpy as np
from threadpoolctl import threadpool_limits

from prediction.compare import metrics as M
from prediction.compare import protocol as P
from prediction.compare import run as R
from prediction.compare import tasks as T
from prediction.compare.models import gbt, gbt_duration
from prediction.predictor.tool_baseline import CLASSES

MODELS = {"gbt_next_tool": ("next_tool", gbt), "gbt_duration": ("tool_duration", gbt_duration)}
REPEATS = 5
SHOW = ("__none__", "Read", "Edit", "*Search")     # next tool: classes whose first tree is printed
DEPTH = 3


def usage(m, features) -> dict:
    """Per feature: how many splits use it, and the total gain of those splits, over every tree."""
    splits, gain = np.zeros(len(features)), np.zeros(len(features))
    for rnd in m.m._predictors:
        for tree in rnd:
            n = tree.nodes[~tree.nodes["is_leaf"].astype(bool)]
            np.add.at(splits, n["feature_idx"], 1)
            np.add.at(gain, n["feature_idx"], n["gain"])
    return {f: {"splits": int(splits[i]), "gain_share": float(gain[i] / gain.sum())} for i, f in enumerate(features)}


def describe(m, tree, features, node=0, depth=0, lines=None) -> list[str]:
    """The top levels of one tree, categories by name."""
    lines = [] if lines is None else lines
    n = tree.nodes[node]
    pad = "    " * depth
    if n["is_leaf"] or depth == DEPTH:
        lines.append(f"{pad}-> {n['value']:+.3f}  ({int(n['count']):,} rows)" + ("" if n["is_leaf"] else "  ..."))
        return lines
    f = features[n["feature_idx"]]
    if n["is_categorical"]:
        bits = tree.raw_left_cat_bitsets[n["bitset_idx"]]
        names = {v: k for k, v in m.vocab[f].items()}
        left = [str(names[k]) for k in sorted(names) if bits[k // 32] >> (k % 32) & 1]
        rule = f"{f} in {{{', '.join(left)}}}"
    else:
        rule = f"{f} <= {n['num_threshold']:g}"
    lines.append(f"{pad}if {rule}:   ({int(n['count']):,} rows)")
    describe(m, tree, features, n["left"], depth + 1, lines)
    lines.append(f"{pad}else:")
    describe(m, tree, features, n["right"], depth + 1, lines)
    return lines


def scorer(task, m, rows):
    """The step-averaged primary score of the model on a (possibly shuffled) feature matrix of `rows`."""
    y = [T.actual(task, r) for r in rows]
    if task == "next_tool":
        onehot = np.eye(len(CLASSES))[y]

        def score(X):
            with threadpool_limits(m.threads):
                p = m.m.predict_proba(X)
            probs = np.full((len(rows), len(CLASSES)), 1e-9)
            probs[:, m.m.classes_] = p
            probs /= probs.sum(axis=1, keepdims=True)
            return R.primary(task, rows, {"brier": ((probs - onehot) ** 2).sum(axis=1)})
        return score

    def score(X):
        return R.primary(task, rows, M.time(m.points_from(m.proba_matrix(X)), y))
    return score


def duration_rows(fit, tune, m, path) -> None:
    """Per-row CRPS on the tuning week of the trees, predictor 2 and the category table, all fitted on `fit`."""
    others = {}
    for name in (R.REFERENCE["tool_duration"], R.BASELINE["tool_duration"]):
        c = R.config(name)
        o = R.build(c, c["grid"][0])
        o.fit(fit)
        others[name] = R.score("tool_duration", o, tune)["crps"]
    mine = R.score("tool_duration", m, tune)["crps"]
    with open(path, "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["session", "day", "turn", "step", "cat", "actual_s", "trees_crps_s", "p2_crps_s", "category_crps_s"])
        for i, r in enumerate(tune):
            w.writerow([*T.key("tool_duration", r), r["cat"].lstrip("*"), round(T.actual("tool_duration", r), 3), round(float(mine[i]), 4),
                        round(float(others[R.REFERENCE["tool_duration"]][i]), 4), round(float(others[R.BASELINE["tool_duration"]][i]), 4)])
    print(f"  per-row tuning-week scores -> {path}", flush=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--model", choices=sorted(MODELS), default="gbt_next_tool")
    name = ap.parse_args().model
    task, module = MODELS[name]
    features = module.CATEGORICAL + module.NUMERIC
    metric = P.PRIMARY[task]
    t0 = time.time()
    settings = json.load(open(os.path.join(P.RESULTS, task, f"{name}.json")))["settings"]
    rows = T.load(task, P.FIT_DAYS + P.TUNE_DAYS)
    out = {"model": name, "settings": settings, "features": {"categorical": list(module.CATEGORICAL), "numeric": list(module.NUMERIC)}}

    final = R.build(R.config(name), settings)
    final.fit(rows)
    folder = os.path.join(P.ROWS_OUT, task)
    os.makedirs(folder, exist_ok=True)
    joblib.dump(final, os.path.join(folder, f"{name}.joblib"))
    out["validated_model"] = {"fit_on": [P.FIT_DAYS[0], P.TUNE_DAYS[-1]], "rounds": final.n_iter,
                              "trees": final.n_iter * len(final.m._predictors[0]), "usage": usage(final, features)}
    if task == "next_tool":
        out["validated_model"]["first_trees"] = {
            c: describe(final, final.m._predictors[0][list(final.m.classes_).index(CLASSES.index(c))], features) for c in SHOW}
    else:
        out["validated_model"]["bin_edges_s"] = [round(float(e), 4) for e in final.edges]
    print(f"validated model: {final.n_iter} rounds, saved ({time.time() - t0:.0f} s)", flush=True)
    del final

    fit, tune = T.split(rows, P.FIT_DAYS), T.scored(task, T.split(rows, P.TUNE_DAYS))
    del rows
    m = R.build(R.config(name), settings)
    m.fit(fit)
    X = m.matrix(tune)
    score = scorer(task, m, tune)
    base = score(X)
    print(f"tuning-week model: {m.n_iter} rounds, {metric} {base:.4f} ({time.time() - t0:.0f} s)", flush=True)
    rng = np.random.default_rng(0)
    imp = {}
    for j, f in enumerate(features):
        rises = []
        for _ in range(REPEATS):
            Xs = X.copy()
            Xs[:, j] = rng.permutation(Xs[:, j])
            rises.append(score(Xs) - base)
        imp[f] = {f"{metric}_rise": float(np.mean(rises)), "relative": float(np.mean(rises) / base), "sd": float(np.std(rises))}
        print(f"  shuffled {f:20} {metric} {np.mean(rises):+.4f}", flush=True)
    out["shuffle_importance"] = {"model_fit_on": [P.FIT_DAYS[0], P.FIT_DAYS[-1]], "scored_on": [P.TUNE_DAYS[0], P.TUNE_DAYS[-1]],
                                 "rows": len(tune), "repeats": REPEATS, metric: base, "rounds": m.n_iter,
                                 "by_feature": dict(sorted(imp.items(), key=lambda kv: -kv[1]["relative"]))}
    if task == "tool_duration":
        duration_rows(fit, tune, m, os.path.join(folder, f"{name}_tune_rows.csv"))
    path = os.path.join(folder, f"{name}_internals.json")
    json.dump(out, open(path, "w"), indent=1)
    print(f"wrote {path} ({time.time() - t0:.0f} s)")


if __name__ == "__main__":
    main()
