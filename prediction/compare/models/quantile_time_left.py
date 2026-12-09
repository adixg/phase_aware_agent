"""Distributional quantile trees using the original time-left feature allowlist."""

from collections import Counter

import numpy as np
from sklearn.ensemble import HistGradientBoostingRegressor
from threadpoolctl import threadpool_limits

from prediction.compare.models.gbt_time_left import CATEGORICAL, NUMERIC, N_POINTS

QUANTILES = (0.005, 0.025, 0.05, 0.10, 0.20, 0.30, 0.40, 0.50, 0.60, 0.70,
             0.80, 0.85, 0.90, 0.925, 0.95, 0.975, 0.99, 0.995, 0.999)
POINT_LEVELS = (np.arange(N_POINTS) + 0.5) / N_POINTS
CATEGORY_INDICES = list(range(len(CATEGORICAL)))


def distribution(quantiles, log_target):
    """Rearrange crossed quantiles, then interpolate on the fitted target scale."""
    ordered = np.sort(quantiles, axis=1)
    points = np.array([np.interp(POINT_LEVELS, QUANTILES, row) for row in ordered])
    return np.maximum(0.0, np.expm1(points) if log_target else points)


class QuantileTimeLeft:
    task = "time_left"

    def __init__(self, iterations, log_target=True, threads=2, **settings):
        self.iterations = iterations
        self.log_target = log_target
        self.threads = threads
        self.settings = settings

    def fit(self, rows):
        self.vocab = {}
        for field in CATEGORICAL:
            counts = Counter(r[field] for r in rows if r.get(field))
            self.vocab[field] = {v: i for i, (v, _) in enumerate(counts.most_common(255))}
        target = np.array([r["rem_path_s"] for r in rows])
        if not np.all(np.isfinite(target) & (target >= 0)):
            raise ValueError("remaining system time must be finite and nonnegative")
        self.fit_quantiles(self.matrix(rows), np.log1p(target) if self.log_target else target)

    def matrix(self, rows):
        x = np.empty((len(rows), len(CATEGORICAL) + len(NUMERIC)))
        for col, field in enumerate(CATEGORICAL):
            x[:, col] = [self.vocab[field].get(r.get(field), np.nan) for r in rows]
        for col, field in enumerate(NUMERIC, len(CATEGORICAL)):
            x[:, col] = [r.get(field) for r in rows]
        return x

    def points(self, rows):
        if not len(rows):
            return []
        return list(distribution(self.predict_quantiles(self.matrix(rows)), self.log_target))


class LightGBMTimeLeft(QuantileTimeLeft):
    def fit_quantiles(self, x, y):
        from lightgbm import LGBMRegressor

        self.models = []
        for q in QUANTILES:
            model = LGBMRegressor(objective="quantile", alpha=q, n_estimators=self.iterations,
                                  learning_rate=0.08, n_jobs=self.threads, verbosity=-1,
                                  deterministic=True, force_col_wise=True, random_state=0, **self.settings)
            model.fit(x, y, categorical_feature=CATEGORY_INDICES)
            self.models.append(model.booster_)

    def predict_quantiles(self, x):
        return np.column_stack([m.predict(x, num_threads=self.threads) for m in self.models])


class CatBoostTimeLeft(QuantileTimeLeft):
    def matrix(self, rows):
        # CatBoost expects string categories and represents missing numeric fields as NaN.
        x = super().matrix(rows).astype(object)
        for col, field in enumerate(CATEGORICAL):
            x[:, col] = ["value:" + r[field] if r.get(field) else "missing" for r in rows]
        return x

    def fit_quantiles(self, x, y):
        from catboost import CatBoostRegressor

        alphas = ",".join(str(q) for q in QUANTILES)
        self.model = CatBoostRegressor(
            loss_function=f"MultiQuantile:alpha={alphas}", iterations=self.iterations,
            learning_rate=0.1, thread_count=self.threads, random_seed=0,
            allow_writing_files=False, verbose=False, cat_features=CATEGORY_INDICES, **self.settings,
        )
        self.model.fit(x, y)

    def predict_quantiles(self, x):
        return self.model.predict(x, thread_count=self.threads)


class HGBQuantileTimeLeft(QuantileTimeLeft):
    def fit_quantiles(self, x, y):
        with threadpool_limits(limits=self.threads):
            self.models = [
                HistGradientBoostingRegressor(
                    loss="quantile", quantile=q, max_iter=self.iterations, learning_rate=0.08,
                    categorical_features=CATEGORY_INDICES, early_stopping=False,
                    l2_regularization=2.0, random_state=0, **self.settings,
                ).fit(x, y) for q in QUANTILES
            ]

    def predict_quantiles(self, x):
        with threadpool_limits(limits=self.threads):
            return np.column_stack([m.predict(x) for m in self.models])
