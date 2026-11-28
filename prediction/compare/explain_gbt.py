"""Look inside the validated gradient-boosted trees for the next tool (gbt_next_tool).

    python -m prediction.compare.explain_gbt

1. Refits the validated setting on May 17 - Aug 22 (as --validate did), saves it with joblib, and summarises it: rounds,
   trees, how often and how profitably each feature is split on, and the top levels of a few trees.
2. Refits the same setting on May 17 - Aug 15 (as --tune did) and measures shuffle importance on Aug 16 - 22, which
   that model never saw: how much the step-averaged Brier score rises when one feature's column is shuffled across rows.
The validation week (Aug 23 - Sep 1) is not read.

Writes data/freeinference/compare/next_tool/gbt_next_tool.joblib and gbt_next_tool_internals.json next to it.
"""

from __future__ import annotations

import json
import os
import time

import joblib
import numpy as np
from threadpoolctl import threadpool_limits

from prediction.compare import protocol as P
from prediction.compare import run as R
from prediction.compare import tasks as T
from prediction.compare.models.gbt import CATEGORICAL, NUMERIC
from prediction.predictor.tool_baseline import CLASSES

NAME, TASK = "gbt_next_tool", "next_tool"
FEATURES = CATEGORICAL + NUMERIC
REPEATS = 5
SHOW = ("__none__", "Read", "Edit", "*Search")     # classes whose first tree is printed
DEPTH = 3


def build(settings):
    return R.build(R.config(NAME), settings)


def usage(m) -> dict:
    """Per feature: how many splits use it, and the total gain of those splits, over every tree."""
    splits, gain = np.zeros(len(FEATURES)), np.zeros(len(FEATURES))
    for rnd in m.m._predictors:
        for tree in rnd:
            n = tree.nodes[~tree.nodes["is_leaf"].astype(bool)]
            np.add.at(splits, n["feature_idx"], 1)
            np.add.at(gain, n["feature_idx"], n["gain"])
    return {f: {"splits": int(splits[i]), "gain_share": float(gain[i] / gain.sum())} for i, f in enumerate(FEATURES)}


def describe(m, tree, node=0, depth=0, lines=None) -> list[str]:
    """The top levels of one tree, categories by name."""
    lines = [] if lines is None else lines
    n = tree.nodes[node]
    pad = "    " * depth
    if n["is_leaf"] or depth == DEPTH:
        lines.append(f"{pad}-> {n['value']:+.3f}  ({int(n['count']):,} rows)" + ("" if n["is_leaf"] else "  ..."))
        return lines
    f = FEATURES[n["feature_idx"]]
    if n["is_categorical"]:
        bits = tree.raw_left_cat_bitsets[n["bitset_idx"]]
        names = {v: k for k, v in m.vocab[f].items()}
        left = [str(names[k]) for k in sorted(names) if bits[k // 32] >> (k % 32) & 1]
        rule = f"{f} in {{{', '.join(left)}}}"
    else:
        rule = f"{f} <= {n['num_threshold']:g}"
    lines.append(f"{pad}if {rule}:   ({int(n['count']):,} rows)")
    describe(m, tree, n["left"], depth + 1, lines)
    lines.append(f"{pad}else:")
    describe(m, tree, n["right"], depth + 1, lines)
    return lines


def brier(m, X, rows) -> float:
    with threadpool_limits(m.threads):
        p = m.m.predict_proba(X)
    probs = np.full((len(rows), len(CLASSES)), 1e-9)
    probs[:, m.m.classes_] = p
    probs /= probs.sum(axis=1, keepdims=True)
    return R.primary(TASK, rows, {"brier": ((probs - np.eye(len(CLASSES))[[T.actual(TASK, r) for r in rows]]) ** 2).sum(axis=1)})


def main():
    t0 = time.time()
    settings = json.load(open(os.path.join(P.RESULTS, TASK, f"{NAME}.json")))["settings"]
    rows = T.load(TASK, P.FIT_DAYS + P.TUNE_DAYS)
    out = {"model": NAME, "settings": settings, "features": {"categorical": list(CATEGORICAL), "numeric": list(NUMERIC)}}

    final = build(settings)
    final.fit(rows)
    folder = os.path.join(P.ROWS_OUT, TASK)
    os.makedirs(folder, exist_ok=True)
    joblib.dump(final, os.path.join(folder, f"{NAME}.joblib"))
    out["validated_model"] = {"fit_on": [P.FIT_DAYS[0], P.TUNE_DAYS[-1]], "rounds": final.n_iter,
                              "trees": final.n_iter * len(final.m._predictors[0]), "usage": usage(final),
                              "first_trees": {c: describe(final, final.m._predictors[0][list(final.m.classes_).index(CLASSES.index(c))])
                                              for c in SHOW}}
    print(f"validated model: {final.n_iter} rounds, saved ({time.time() - t0:.0f} s)", flush=True)

    fit, tune = T.split(rows, P.FIT_DAYS), T.scored(TASK, T.split(rows, P.TUNE_DAYS))
    del rows
    m = build(settings)
    m.fit(fit)
    X = m.matrix(tune)
    base = brier(m, X, tune)
    rng = np.random.default_rng(0)
    imp = {}
    for j, f in enumerate(FEATURES):
        rises = []
        for _ in range(REPEATS):
            Xs = X.copy()
            Xs[:, j] = rng.permutation(Xs[:, j])
            rises.append(brier(m, Xs, tune) - base)
        imp[f] = {"brier_rise": float(np.mean(rises)), "relative": float(np.mean(rises) / base), "sd": float(np.std(rises))}
        print(f"  shuffled {f:20} Brier +{np.mean(rises):.4f}", flush=True)
    out["shuffle_importance"] = {"model_fit_on": [P.FIT_DAYS[0], P.FIT_DAYS[-1]], "scored_on": [P.TUNE_DAYS[0], P.TUNE_DAYS[-1]],
                                 "rows": len(tune), "repeats": REPEATS, "brier": base, "rounds": m.n_iter,
                                 "by_feature": dict(sorted(imp.items(), key=lambda kv: -kv[1]["brier_rise"]))}
    path = os.path.join(folder, f"{NAME}_internals.json")
    json.dump(out, open(path, "w"), indent=1)
    print(f"wrote {path} ({time.time() - t0:.0f} s)")


if __name__ == "__main__":
    main()
