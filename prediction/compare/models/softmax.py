"""Softmax (multinomial logistic) regression for the next tool, with scikit-learn.

Unlike the tables, it adds up evidence from every feature side by side, so it can use features a fixed chain cannot
(error flags, result size, finish reason, model) without splitting the data into ever smaller cells.

Features (all known at the request's admission; one-hot unless noted):
  main    the previous three tools, the step bucket, harness, model, the turn's most-used tool so far, the previous
          round's finish reason; numeric: whether the previous round had an error, its width (capped at 8, scaled), and
          log1p of its result tokens (scaled)
  pairs   main, plus pairs that a linear model cannot form on its own: previous tool x the one before, previous tool x
          harness, previous tool x step bucket
Settings: features ("main" or "pairs"), C (inverse L2 strength), max_iter.
"""

from __future__ import annotations

import math

import numpy as np
from sklearn.feature_extraction import DictVectorizer
from sklearn.linear_model import LogisticRegression

from prediction.predictor.online_baseline import step_bucket
from prediction.predictor.tool_baseline import CLASSES, CODE


def features(r: dict, pairs: bool) -> dict:
    p1, p2, p3, sb = r["prev1_cat"], r["prev2_cat"], r["prev3_cat"], step_bucket(r["step"])
    f = {f"p1={p1}": 1, f"p2={p2}": 1, f"p3={p3}": 1, f"step={sb}": 1, f"harness={r['harness']}": 1,
         f"model={r['model']}": 1, f"dom={r['dom']}": 1, f"finish={r['prev1_finish']}": 1,
         "err": float((r["prev1_errors"] or 0) > 0), "width": min(r["prev1_width"] or 0, 8) / 8,
         "result": math.log1p(r["prev1_result_tokens"] or 0) / 10}
    if pairs:
        f[f"p1p2={p1}|{p2}"] = 1
        f[f"p1h={p1}|{r['harness']}"] = 1
        f[f"p1step={p1}|{sb}"] = 1
    return f


class SoftmaxNextTool:
    task = "next_tool"

    def __init__(self, features="main", C=1.0, max_iter=300):
        self.pairs, self.C, self.max_iter = features == "pairs", C, max_iter

    def fit(self, rows):
        self.vec = DictVectorizer(sparse=True)
        X = self.vec.fit_transform(features(r, self.pairs) for r in rows)
        y = np.array([CODE[r["next_cat"]] for r in rows])
        self.m = LogisticRegression(C=self.C, max_iter=self.max_iter, tol=1e-4)
        self.m.fit(X, y)

    def proba(self, rows) -> np.ndarray:
        X = self.vec.transform(features(r, self.pairs) for r in rows)
        P = np.full((len(rows), len(CLASSES)), 1e-9)
        P[:, self.m.classes_] = self.m.predict_proba(X)       # a class never seen in training keeps a tiny probability
        return P / P.sum(axis=1, keepdims=True)
