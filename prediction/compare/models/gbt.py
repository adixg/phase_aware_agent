"""Gradient-boosted trees for the next tool, with scikit-learn's HistGradientBoostingClassifier.

Unlike softmax regression, trees can form combinations of features on their own (for example: after a Read, in the pi
harness, late in the turn, following an error), and they split raw numbers at learned thresholds instead of using one
straight-line weight.

Features (all known at the request's admission):
  categorical  the previous three tools (None, "no tool yet", is its own value), harness, model, the turn's most-used
               tool so far, the previous round's finish reason
  numeric      the step (capped at 200), the previous round's errors, width and result tokens
A category not seen in fitting is treated as missing.

Settings: learning_rate, max_leaf_nodes, max_iter (an upper bound: training stops early when a 10% slice of the fit rows,
held aside, stops improving for 20 rounds), min_samples_leaf, l2_regularization, threads.
"""

from __future__ import annotations

import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
from threadpoolctl import threadpool_limits

from prediction.predictor.tool_baseline import CLASSES, CODE

CATEGORICAL = ("prev1_cat", "prev2_cat", "prev3_cat", "harness", "model", "dom", "prev1_finish")
NUMERIC = ("step", "prev1_errors", "prev1_width", "prev1_result_tokens")
MAX_STEP = 200


class GBTNextTool:
    task = "next_tool"

    def __init__(self, learning_rate=0.1, max_leaf_nodes=31, max_iter=500, min_samples_leaf=100, l2_regularization=1.0,
                 threads=3):
        self.settings = dict(learning_rate=learning_rate, max_leaf_nodes=max_leaf_nodes, max_iter=max_iter,
                             min_samples_leaf=min_samples_leaf, l2_regularization=l2_regularization)
        self.threads = threads

    def matrix(self, rows) -> np.ndarray:
        X = np.full((len(rows), len(CATEGORICAL) + len(NUMERIC)), np.nan)
        for i, r in enumerate(rows):
            for j, f in enumerate(CATEGORICAL):
                X[i, j] = self.vocab[f].get(r[f], np.nan)
            for j, f in enumerate(NUMERIC, len(CATEGORICAL)):
                v = r[f]
                X[i, j] = np.nan if v is None else (min(v, MAX_STEP) if f == "step" else v)
        return X

    def fit(self, rows):
        self.vocab = {f: {v: k for k, v in enumerate(sorted({r[f] for r in rows}, key=str))} for f in CATEGORICAL}
        y = np.array([CODE[r["next_cat"]] for r in rows])
        self.m = HistGradientBoostingClassifier(**self.settings, categorical_features=list(range(len(CATEGORICAL))),
                                                early_stopping=True, validation_fraction=0.1, n_iter_no_change=20,
                                                random_state=0)
        with threadpool_limits(self.threads):
            self.m.fit(self.matrix(rows), y)
        self.n_iter = int(self.m.n_iter_)

    def proba(self, rows) -> np.ndarray:
        with threadpool_limits(self.threads):
            p = self.m.predict_proba(self.matrix(rows))
        P = np.full((len(rows), len(CLASSES)), 1e-9)
        P[:, self.m.classes_] = p                        # a class never seen in fitting keeps a tiny probability
        return P / P.sum(axis=1, keepdims=True)
