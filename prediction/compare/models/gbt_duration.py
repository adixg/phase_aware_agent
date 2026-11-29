"""Gradient-boosted trees for the tool round's duration, as a distribution: classification over time bins.

The round time (seconds, capped at 3,600) is cut into bins fixed from the fit rows' own times: equal-count bins, plus
finer bins in the upper tail (the CRPS is dominated by long rounds), plus the cap itself as its own bin when rounds sit
on it. scikit-learn's HistGradientBoostingClassifier gives a probability for each bin. Inside a bin, the fit rows' own
times give its shape (51 within-bin percentiles), so the forecast is a full distribution, not a histogram of bin
centres: N_POINTS evenly spaced percentiles of the mix, the same form as the table models give, scored by the same CRPS.

Classification rather than quantile regression: one model gives one coherent distribution (no crossing quantiles), and
the trees can put mass on two separate modes (a quick tool, or a slow one).

Features (all known at event R: the response has finished and named its tools; none have returned; the loader is
analysis/dag/duration_eval_16w.load):
  categorical  this round's first tool, the previous two rounds' first tools, harness, LLM, this response's finish reason
  numeric      step (capped at 200), width (tools in this round), the last time a round of the same tool took in this
               session, the previous round's time, this response's output tokens and generation time, the previous
               round's result tokens and errors, the round time spent so far in this turn, the session's mean wall time
               per earlier turn, the user's mean work per earlier turn
A category not seen in fitting is treated as missing.

Settings: learning_rate, max_leaf_nodes, max_iter (an upper bound: training stops early when a 10% slice of the fit rows,
held aside, stops improving for 20 rounds), min_samples_leaf, l2_regularization, threads.
"""

from __future__ import annotations

import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
from threadpoolctl import threadpool_limits

from prediction.predictor.duration_baseline import CAP_MS

CATEGORICAL = ("cat", "cat2", "cat3", "harness", "model", "finish")
NUMERIC = ("step", "width", "samecat", "prevdur", "completion", "gen_s", "prev_result_tokens", "prev_errors",
           "turn_stall_s", "sess_wall_s", "user_work_s")
MAX_STEP = 200
CAP_S = CAP_MS / 1000
BODY_BINS = 28                                   # equal-count bins over the whole range ...
TAIL_QUANTILES = (0.98, 0.99, 0.995, 0.999)      # ... and finer edges in the upper tail
WITHIN = np.linspace(0, 1, 51)                   # percentiles kept inside each bin
N_POINTS = 200


def bin_edges(times: np.ndarray) -> np.ndarray:
    """Upper-exclusive edges: bin b holds edges[b-1] <= t < edges[b]; the last edge is the cap, so a capped round is
    its own bin when any round sits on the cap."""
    qs = np.concatenate([np.arange(1, BODY_BINS) / BODY_BINS, TAIL_QUANTILES])
    edges = np.unique(np.quantile(times, qs))
    edges = edges[(edges > times.min()) & (edges < CAP_S)]
    return np.append(edges, CAP_S)


class GBTDuration:
    task = "tool_duration"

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
        X[:, self.empty] = 0.0                   # a column with no value in fitting carries nothing (sklearn cannot bin it)
        return X

    def label(self, times: np.ndarray) -> np.ndarray:
        return np.searchsorted(self.edges, times, side="right")

    def fit(self, rows):
        self.vocab = {f: {v: k for k, v in enumerate(sorted({r[f] for r in rows}, key=str))} for f in CATEGORICAL}
        self.empty = [j for j, f in enumerate(NUMERIC, len(CATEGORICAL)) if all(r[f] is None for r in rows)]
        times = np.array([r["dur_ms"] / 1000 for r in rows])
        self.edges = bin_edges(times)
        y = self.label(times)
        self.n_bins = len(self.edges) + 1
        self.within = np.array([np.quantile(times[y == b], WITHIN) if (y == b).any() else np.full(len(WITHIN), np.nan)
                                for b in range(self.n_bins)])
        self.m = HistGradientBoostingClassifier(**self.settings, categorical_features=list(range(len(CATEGORICAL))),
                                                early_stopping=True, validation_fraction=0.1, n_iter_no_change=20,
                                                random_state=0)
        with threadpool_limits(self.threads):
            self.m.fit(self.matrix(rows), y)
        self.n_iter = int(self.m.n_iter_)

    def proba_matrix(self, X: np.ndarray) -> np.ndarray:
        """Probability of each time bin (rows x n_bins), from a feature matrix."""
        with threadpool_limits(self.threads):
            p = self.m.predict_proba(X)
        P = np.zeros((len(X), self.n_bins))
        P[:, self.m.classes_] = p
        return P / P.sum(axis=1, keepdims=True)

    def proba(self, rows) -> np.ndarray:
        return self.proba_matrix(self.matrix(rows))

    def points_from(self, P: np.ndarray, chunk: int = 4000) -> list[np.ndarray]:
        """N_POINTS evenly spaced percentiles, at (k + 0.5) / N_POINTS, of each row's distribution, in seconds: find the
        bin holding each percentile, then interpolate within that bin's own percentiles (WITHIN is an even grid)."""
        if len(P) > chunk:
            return [x for i in range(0, len(P), chunk) for x in self.points_from(P[i:i + chunk], chunk)]
        q = (np.arange(N_POINTS) + 0.5) / N_POINTS
        cum = np.cumsum(P, axis=1)
        b = np.minimum((cum[:, :, None] < q[None, None, :]).sum(axis=1), self.n_bins - 1)        # rows x N_POINTS
        p_b = np.take_along_axis(P, b, axis=1)
        below = np.take_along_axis(cum, b, axis=1) - p_b
        pos = np.clip((q[None, :] - below) / np.maximum(p_b, 1e-12), 0, 1) * (len(WITHIN) - 1)
        lo = np.minimum(np.floor(pos).astype(int), len(WITHIN) - 2)
        frac = pos - lo
        x = self.within[b, lo] * (1 - frac) + self.within[b, lo + 1] * frac
        return list(x)

    def points(self, rows) -> list[np.ndarray]:
        return self.points_from(self.proba(rows))
