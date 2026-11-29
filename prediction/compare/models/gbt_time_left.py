"""Turn-start distribution of uncapped remaining system time in seconds."""

import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
from threadpoolctl import threadpool_limits

from prediction.compare.models.gbt_duration import N_POINTS, WITHIN

CATEGORICAL = ("harness", "model")
NUMERIC = (
    "turn_idx", "first_prompt", "idle_before_s", "elapsed_s",
    "prior_mean_calls", "prior_last_calls", "prior_last_wall_s",
    "prior_mean_work_s", "prior_mean_idle_s", "user_sessions",
    "user_mean_turns", "user_mean_calls", "user_mean_path_s",
)
# Allocate additional classes to the upper tail. All seconds-valued edges
# and all within-class percentiles are estimated on the current fit only.
BIN_QUANTILES = (*np.arange(1, 12) / 12, 0.95, 0.975, 0.99, 0.995)


class GBTTimeLeft:
    task = "time_left"

    def __init__(self, max_leaf_nodes, min_samples_leaf, max_iter, threads=3):
        self.classifier = HistGradientBoostingClassifier(
            categorical_features=list(range(len(CATEGORICAL))),
            max_leaf_nodes=max_leaf_nodes, min_samples_leaf=min_samples_leaf,
            max_iter=max_iter, learning_rate=0.08, l2_regularization=2.0,
            early_stopping=False, random_state=0,
        )
        self.threads = threads

    def matrix(self, rows):
        matrix = np.full((len(rows), len(CATEGORICAL) + len(NUMERIC)), np.nan)
        for column, field in enumerate(CATEGORICAL):
            matrix[:, column] = [self.vocab[field].get(r.get(field), np.nan) for r in rows]
        for column, field in enumerate(NUMERIC, len(CATEGORICAL)):
            matrix[:, column] = [r.get(field) for r in rows]
        matrix[:, self.empty] = 0.0
        return matrix

    def fit(self, rows):
        self.vocab = {}
        for field in CATEGORICAL:
            values, counts = np.unique([r.get(field) or "" for r in rows], return_counts=True)
            most_common = np.argsort(-counts, kind="stable")[:self.classifier.max_bins]
            self.vocab[field] = {values[j]: i for i, j in enumerate(most_common) if values[j]}
        self.empty = [i for i, field in enumerate(CATEGORICAL + NUMERIC)
                      if all(r.get(field) is None or r.get(field) == "" for r in rows)]
        times = np.array([r["rem_path_s"] for r in rows])
        edges = np.unique(np.quantile(times, BIN_QUANTILES))
        labels = np.searchsorted(edges, times, side="right")
        self.within = np.array([np.quantile(times[labels == b], WITHIN) for b in np.unique(labels)])
        if len(self.within) > 1:
            with threadpool_limits(self.threads):
                self.classifier.fit(self.matrix(rows), labels)

    def points(self, rows):
        if len(rows) == 0:
            return []
        q = (np.arange(N_POINTS) + 0.5) / N_POINTS
        if len(self.within) == 1:
            return [np.interp(q, WITHIN, self.within[0]) for _ in rows]
        with threadpool_limits(self.threads):
            probabilities = self.classifier.predict_proba(self.matrix(rows))
        points = []
        for p in probabilities:
            cumulative = np.cumsum(p)
            bins = np.minimum(np.searchsorted(cumulative, q), len(p) - 1)
            within = np.clip((q - cumulative[bins] + p[bins]) / p[bins], 0, 1)
            positions = within * (len(WITHIN) - 1)
            lower = np.minimum(positions.astype(int), len(WITHIN) - 2)
            weight = positions - lower
            points.append((1 - weight) * self.within[bins, lower] + weight * self.within[bins, lower + 1])
        return points
