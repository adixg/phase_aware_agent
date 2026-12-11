"""More challengers for the tool round's duration (task tool_duration), each a different kind of model:

  lognormal_duration  linear regression of log time (ridge), with a constant spread or a second ridge model of the spread
                      (heteroscedastic); the forecast is that log-normal, cut at the 3,600 s cap
  softmax_duration    multinomial logistic regression over the time bins the trees use (gbt_duration.bin_edges)
  mlp_duration        a small neural network (scikit-learn MLPClassifier) over the same bins
  knn_duration        nearest neighbours: the times of the k past rounds of the same tool most like this one

The binned models turn bin probabilities into a distribution exactly as gbt_duration does (each bin's shape from the fit
rows' own times), so they differ from the trees only in the model. Every model gives N_POINTS evenly spaced percentiles
in seconds, the form the comparison scores.

Inputs are those of gbt_duration (all known at event R; analysis/dag/duration_eval_16w.load): this round's first tool, the
previous two rounds' first tools, harness, LLM and finish reason (one-hot), and the numbers step, width, the same tool's last
time in this session, the previous round's time, output tokens, generation time, the previous round's result tokens and
errors, round time so far this turn, session and user history. Times and token counts enter as log1p; a missing number is
0 with its own missing flag. `features="pairs"` adds tool-specific copies of the two strongest numbers (same tool's last
time, previous round's time) and tool x harness, which a linear model cannot form by itself.
"""

from __future__ import annotations

import math

import numpy as np
import warnings

from scipy.special import ndtri
from sklearn.feature_extraction import DictVectorizer
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.neighbors import NearestNeighbors
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import MaxAbsScaler, StandardScaler
from threadpoolctl import threadpool_limits

from prediction.compare.models.gbt_duration import CAP_S, N_POINTS, WITHIN, GBTDuration, bin_edges

CATEGORICAL = ("cat", "cat2", "cat3", "harness", "model", "finish")
LOG_NUMERIC = ("samecat", "prevdur", "completion", "gen_s", "prev_result_tokens", "turn_stall_s", "sess_wall_s", "user_work_s")
MAX_STEP = 200
T_MIN = 0.01                                     # seconds: the floor before taking a log
Q = (np.arange(N_POINTS) + 0.5) / N_POINTS       # the percentiles every forecast is given at


def times_of(rows) -> np.ndarray:
    return np.array([r["dur_ms"] / 1000 for r in rows])


def features(r: dict, pairs: bool) -> dict:
    f = {f"{c}={r[c]}": 1.0 for c in CATEGORICAL}
    f["step"] = math.log1p(min(r["step"], MAX_STEP))
    f["width"] = float(min(r["width"] or 0, 8))
    f["errors"] = float((r["prev_errors"] or 0) > 0)
    for c in LOG_NUMERIC:
        if r[c] is None:
            f[f"{c}_missing"] = 1.0
        else:
            f[c] = math.log1p(max(r[c], 0.0))
    if pairs:
        cat = r["cat"]
        for c in ("samecat", "prevdur"):
            if r[c] is not None:
                f[f"{c}|cat={cat}"] = f[c]
        f[f"cat={cat}|harness={r['harness']}"] = 1.0
    return f


class Encoder:
    """One-hot categories and scaled numbers, as a sparse matrix; a category not seen in fitting is dropped."""

    def __init__(self, pairs: bool):
        self.pairs = pairs

    def fit_transform(self, rows):
        self.vec = DictVectorizer(sparse=True)
        X = self.vec.fit_transform(features(r, self.pairs) for r in rows)
        self.scale = MaxAbsScaler()
        return self.scale.fit_transform(X).tocsr()

    def transform(self, rows):
        return self.scale.transform(self.vec.transform(features(r, self.pairs) for r in rows)).tocsr()


class Binned:
    """The trees' time bins and within-bin shapes, and their way of turning bin probabilities into percentiles."""

    points_from = GBTDuration.points_from

    def set_bins(self, times: np.ndarray) -> np.ndarray:
        self.edges = bin_edges(times)
        y = np.searchsorted(self.edges, times, side="right")
        self.n_bins = len(self.edges) + 1
        self.within = np.array([np.quantile(times[y == b], WITHIN) if (y == b).any() else np.full(len(WITHIN), np.nan)
                                for b in range(self.n_bins)])
        return y

    def full(self, p: np.ndarray, classes: np.ndarray) -> np.ndarray:
        P = np.zeros((len(p), self.n_bins))
        P[:, classes] = p
        return P / P.sum(axis=1, keepdims=True)


class LognormalDuration:
    task = "tool_duration"

    def __init__(self, alpha=1.0, hetero=False, features="main"):
        self.alpha, self.hetero, self.enc = alpha, hetero, Encoder(features == "pairs")

    def fit(self, rows):
        X = self.enc.fit_transform(rows)
        z = np.log(np.maximum(times_of(rows), T_MIN))
        self.mean = Ridge(alpha=self.alpha).fit(X, z)
        resid = z - self.mean.predict(X)
        if self.hetero:                          # E[log chi-square(1)] = -1.2704: undo it to get the log variance
            self.spread = Ridge(alpha=self.alpha).fit(X, np.log(resid ** 2 + 1e-6))
        else:
            self.sigma = float(resid.std())

    def params(self, rows):
        X = self.enc.transform(rows)
        mu = self.mean.predict(X)
        sigma = np.sqrt(np.exp(self.spread.predict(X) + 1.2704)) if self.hetero else np.full(len(mu), self.sigma)
        return mu, np.clip(sigma, 0.05, 5.0)

    def points(self, rows) -> list[np.ndarray]:
        mu, sigma = self.params(rows)
        z = mu[:, None] + sigma[:, None] * ndtri(Q)[None, :]
        return list(np.minimum(np.exp(z), CAP_S))


class SoftmaxDuration(Binned):
    task = "tool_duration"

    def __init__(self, C=1.0, features="main", max_iter=200, threads=3):
        self.C, self.max_iter, self.threads, self.enc = C, max_iter, threads, Encoder(features == "pairs")

    def fit(self, rows):
        y = self.set_bins(times_of(rows))
        X = self.enc.fit_transform(rows)
        self.m = LogisticRegression(C=self.C, max_iter=self.max_iter, tol=1e-4)
        with threadpool_limits(self.threads):
            self.m.fit(X, y)
        self.n_iter = int(np.max(self.m.n_iter_))

    def proba(self, rows) -> np.ndarray:
        with threadpool_limits(self.threads):
            p = self.m.predict_proba(self.enc.transform(rows))
        return self.full(p, self.m.classes_)

    def points(self, rows) -> list[np.ndarray]:
        return self.points_from(self.proba(rows))


class MLPDuration(Binned):
    task = "tool_duration"

    def __init__(self, hidden=(64,), alpha=1e-4, features="main", max_iter=20, batch_size=512, threads=3):
        self.hidden, self.alpha, self.max_iter, self.batch_size = tuple(hidden), alpha, max_iter, batch_size
        self.threads, self.enc = threads, Encoder(features == "pairs")

    def fit(self, rows):
        """Up to max_iter epochs; stops sooner when the training log loss improves by under 1e-4 for 3 epochs.
        (scikit-learn's early stopping would judge a held-out slice by accuracy over the bins, which says nothing about
        the forecast distribution.)"""
        y = self.set_bins(times_of(rows))
        X = self.enc.fit_transform(rows)
        self.m = MLPClassifier(hidden_layer_sizes=self.hidden, alpha=self.alpha, batch_size=self.batch_size,
                               learning_rate_init=1e-3, max_iter=self.max_iter, tol=1e-4, n_iter_no_change=3,
                               random_state=0)
        with threadpool_limits(self.threads):
            self.m.fit(X, y)
        self.n_iter = int(self.m.n_iter_)

    def proba(self, rows) -> np.ndarray:
        with threadpool_limits(self.threads):
            p = self.m.predict_proba(self.enc.transform(rows))
        return self.full(p, self.m.classes_)

    def points(self, rows) -> list[np.ndarray]:
        return self.points_from(self.proba(rows))


KNN_INPUTS = {"core": ("samecat", "prevdur"),
              "wide": ("samecat", "prevdur", "turn_stall_s", "completion", "gen_s", "sess_wall_s", "user_work_s")}


class KNNDuration:
    """Within this round's tool, the k fit rounds nearest in the chosen numbers (log1p, standardised, each missing value
    replaced by the tool's median plus a missing flag); their times are the forecast. A tool with fewer than k fit
    rounds, or never seen, uses all fit rounds of that tool, or of every tool."""

    task = "tool_duration"

    def __init__(self, k=100, inputs="core", threads=3):
        self.k, self.cols, self.threads = k, KNN_INPUTS[inputs], threads

    def raw(self, rows) -> np.ndarray:
        return np.array([[math.log1p(max(r[c], 0.0)) if r[c] is not None else np.nan for c in self.cols] for r in rows])

    def matrix(self, raw: np.ndarray, cat: str) -> np.ndarray:
        med = self.median.get(cat, self.median[None])
        miss = np.isnan(raw)
        X = np.where(miss, med[None, :], raw)
        return np.hstack([self.scaler.transform(X), miss.astype(float)])

    def fit(self, rows):
        raw, cats, t = self.raw(rows), np.array([r["cat"] for r in rows]), times_of(rows)
        with warnings.catch_warnings():          # an input missing for every round of a tool has no median: use the pooled one
            warnings.simplefilter("ignore", RuntimeWarning)
            self.median = {None: np.nan_to_num(np.nanmedian(raw, axis=0))}
            for c in np.unique(cats):
                m = np.nanmedian(raw[cats == c], axis=0)
                self.median[c] = np.where(np.isnan(m), self.median[None], m)
        self.scaler = StandardScaler().fit(np.where(np.isnan(raw), self.median[None][None, :], raw))
        self.index = {}
        for c in [*np.unique(cats), None]:
            sel = np.ones(len(rows), bool) if c is None else cats == c
            X = self.matrix(raw[sel], c)
            nn = NearestNeighbors(n_neighbors=min(self.k, int(sel.sum())), algorithm="kd_tree").fit(X)
            self.index[c] = (nn, t[sel])

    def points(self, rows) -> list[np.ndarray]:
        raw, cats = self.raw(rows), np.array([r["cat"] for r in rows])
        out = [None] * len(rows)
        for c in np.unique(cats):
            key = c if c in self.index else None
            nn, t = self.index[key]
            idx = np.flatnonzero(cats == c)
            with threadpool_limits(self.threads):
                _, nb = nn.kneighbors(self.matrix(raw[idx], key))
            pts = np.quantile(t[nb], Q, axis=1, method="inverted_cdf").T
            for i, p in zip(idx, pts):
                out[i] = p
        return out
