import numpy as np
import pytest

from analysis.dag.session import FEATURES
from prediction.compare.models import quantile_time_left as Q


def test_quantile_rearrangement_retains_uncapped_tail():
    crossed = np.linspace(20, 12000, len(Q.QUANTILES))[None, ::-1]
    points = Q.distribution(np.log1p(crossed), True)
    assert points.shape == (1, 200)
    assert np.all(np.diff(points) >= 0)
    assert points.min() == pytest.approx(20)
    assert points.max() > 10000


@pytest.mark.parametrize("cls,dependency,settings", [
    (Q.LightGBMTimeLeft, "lightgbm", {"num_leaves": 3, "min_child_samples": 5}),
    (Q.CatBoostTimeLeft, "catboost", {"depth": 3}),
    (Q.HGBQuantileTimeLeft, "sklearn", {"max_leaf_nodes": 3, "min_samples_leaf": 5}),
])
def test_forecast_ignores_future_fields_and_accepts_missing_categories(cls, dependency, settings):
    pytest.importorskip(dependency)
    assert set(Q.CATEGORICAL + Q.NUMERIC) == set(FEATURES)
    rows = [dict(harness="h", model="m" if i % 2 else None, first_prompt=i,
                 rem_path_s=100 * i) for i in range(1, 201)]
    model = cls(iterations=3, **settings)
    model.fit(rows)
    a = dict(rows[-1], harness="unseen", model=None)
    b = dict(a, session="other", user="other", rem_path_s=-1, rem_calls=-1,
             cur_path_s=-1, fut_calls=-1, fut_path_s=-1)
    first, second = model.points([a, b])
    np.testing.assert_array_equal(first, second)
    assert np.all(np.isfinite(first)) and np.all(np.diff(first) >= 0)
    assert first.min() >= 0 and first.max() > 3600
