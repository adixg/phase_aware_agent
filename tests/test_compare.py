"""The model-comparison harness: windows, configs, metrics, the model interface and the comparison."""

import numpy as np
import pytest

from prediction.compare import metrics as M
from prediction.compare import protocol as P
from prediction.compare import run as R
from prediction.compare.models import (KINDS, GBTDuration, GBTNextTool, KNNDuration, LognormalDuration, MLPDuration,
                                       SoftmaxDuration, SoftmaxNextTool, TableNextTool)
from prediction.predictor.empirical_baseline import Marginal
from prediction.predictor.tool_baseline import CODE


def test_the_windows_are_in_time_order_and_validation_is_aug_23_to_sep_1():
    assert P.FIT_DAYS[0] == "2026-05-17" and P.FIT_DAYS[-1] == "2026-08-15"
    assert P.TUNE_DAYS == tuple(f"2026-08-{d}" for d in range(16, 23))
    assert P.VALIDATION_DAYS[0] == "2026-08-23" and P.VALIDATION_DAYS[-1] == "2026-09-01" and len(P.VALIDATION_DAYS) == 10
    assert not set(P.HELDOUT_DAYS) & set(P.FIT_DAYS + P.TUNE_DAYS + P.VALIDATION_DAYS)


def test_every_task_has_a_baseline_and_a_reference_config_and_every_config_is_valid():
    for task in ("next_tool", "tool_duration", "time_left"):
        for name in (R.BASELINE[task], R.REFERENCE[task]):
            c = R.config(name)
            assert c["task"] == task and len(c["grid"]) == 1
    for name in ("softmax_next_tool", "gbt_next_tool", "gbt_duration", "gbt_next_tool_reg", "gbt_duration_reg",
                 "lognormal_duration", "softmax_duration"):
        c = R.config(name)
        assert c["kind"] in KINDS and 6 <= len(c["grid"]) <= P.MAX_GRID
        for settings in c["grid"]:
            R.build(c, settings)


def test_next_tool_scores_on_a_known_case():
    P_ = np.full((2, 17), 1 / 17)
    s = M.next_tool(P_, np.array([0, 5]))
    assert s["brier"][0] == pytest.approx(272 / 289) and s["logloss"][0] == pytest.approx(np.log(17))
    certain = np.zeros((1, 17)); certain[0, 3] = 1
    s = M.next_tool(certain, np.array([3]))
    assert s["brier"][0] == 0 and s["top1"][0] == 1 and s["top3"][0] == 1


def test_time_scores_on_a_known_case():
    s = M.time([np.array([1.0, 2.0, 2.0, 5.0])], [2.0])
    assert s["crps"][0] == pytest.approx(0.25) and s["ae_median"][0] == 0
    assert (s["below_p10"][0], s["below_p50"][0], s["below_p90"][0]) == (0.0, 0.0, 1.0)
    assert M.time([np.array([4.0])], [1.0])["crps"][0] == pytest.approx(3.0)      # one point: the absolute error


def test_marginal_points_are_its_evenly_spaced_percentiles():
    m = Marginal.from_atoms([((v,), 0.25) for v in (10, 20, 30, 40)], 0)
    assert M.marginal_points(m, 4).tolist() == [10, 20, 30, 40]
    assert M.marginal_points(m, 4, scale=0.5).tolist() == [5, 10, 15, 20]


def rows(n=200):
    out = []
    for i in range(n):
        prev, nxt = ("Read", "Edit") if i % 2 else ("Edit", "Read")
        out.append({"prev1_cat": prev, "prev2_cat": None, "prev3_cat": None, "step": 3, "harness": "h", "model": "m",
                    "dom": prev, "prev1_finish": "tool_calls", "prev1_errors": 0.0, "prev1_width": 1.0,
                    "prev1_result_tokens": 100.0, "next_cat": nxt, "session": f"s{i % 20}", "day": "2026-08-01", "turn": 0})
    return out


@pytest.mark.parametrize("model", [TableNextTool(("cat",), 1e-6), SoftmaxNextTool("main", 10.0), SoftmaxNextTool("pairs", 10.0),
                                   GBTNextTool(0.3, 7, max_iter=30, min_samples_leaf=5)])
def test_next_tool_models_give_probabilities_and_learn_an_easy_rule(model):
    data = rows()
    model.fit(data)
    probs = model.proba(data[:4])
    assert probs.shape == (4, 17) and np.allclose(probs.sum(axis=1), 1)
    for r, p in zip(data[:4], probs):
        assert p.argmax() == CODE[r["next_cat"]] and p[CODE[r["next_cat"]]] > 0.8


def test_the_comparison_measures_the_relative_reduction():
    data = [dict(r, step=t) for r in rows(40) for t in (3, 5)]
    a, b = {"brier": np.full(len(data), 0.9)}, {"brier": np.full(len(data), 1.0)}
    res = R.compare("next_tool", data, a, b)
    assert res["reduction"] == pytest.approx(0.10) and res["ci"][0] == pytest.approx(0.10)


def test_an_uncommitted_file_does_not_count_as_on_record(tmp_path):
    path = tmp_path / "new.json"
    path.write_text("{}")
    assert not P.committed(str(path))
    assert P.committed("pyproject.toml") in (True, False)          # tracked; True only when it has no uncommitted edit


def test_gbt_treats_an_unseen_category_as_missing():
    m = GBTNextTool(0.3, 7, max_iter=30, min_samples_leaf=5)
    m.fit(rows())
    p = m.proba([dict(rows()[0], harness="never-seen", model="never-seen")])
    assert p.shape == (1, 17) and np.isclose(p.sum(), 1)



def duration_rows(n=2000, seed=0):
    """Read rounds take about 1 s, Interpreter rounds about 100 s, and a few rounds sit on the cap."""
    rng = np.random.default_rng(seed)
    out = []
    for i in range(n):
        cat = "Read" if i % 2 else "*Interpreter"
        t = min(float(rng.lognormal(np.log(1.0 if cat == "Read" else 100.0), 0.3)), 3600.0) if i % 97 else 3600.0
        out.append({"cat": cat, "cat2": None, "cat3": None, "harness": "h", "model": "m", "finish": "tool_calls",
                    "step": 1 + i % 5, "width": 1.0, "samecat": None, "prevdur": None, "completion": 50.0, "gen_s": 1.0,
                    "prev_result_tokens": None, "prev_errors": None, "turn_stall_s": 0.0, "sess_wall_s": None,
                    "user_work_s": None, "dur_ms": round(t * 1000), "session": f"s{i % 40}", "day": "2026-08-01", "turn": 0})
    return out


def test_gbt_duration_gives_a_distribution_that_separates_fast_and_slow_tools():
    data = duration_rows()
    m = GBTDuration(0.3, 7, max_iter=40, min_samples_leaf=5)
    m.fit(data)
    assert m.edges[-1] == 3600.0 and np.all(np.diff(m.edges) > 0)
    P_ = m.proba(data[:2])
    assert P_.shape == (2, m.n_bins) and np.allclose(P_.sum(axis=1), 1)
    fast, slow = m.points([data[1], data[2]])
    assert len(fast) == len(slow) == 200 and np.all(np.diff(fast) >= 0)
    assert 0.5 < np.median(fast) < 2 and 50 < np.median(slow) < 200
    assert fast.min() >= 0 and slow.max() <= 3600.0
    s = M.time([fast, slow], [1.0, 100.0])
    assert s["crps"][0] < 0.5 and s["crps"][1] < 30


@pytest.mark.parametrize("model", [LognormalDuration(1.0, False), LognormalDuration(1.0, True, "pairs"),
                                   SoftmaxDuration(1.0), SoftmaxDuration(1.0, "pairs"),
                                   MLPDuration((16,), 1e-4, max_iter=100, batch_size=64), KNNDuration(25), KNNDuration(25, "wide")])
def test_duration_challengers_give_a_distribution_that_separates_fast_and_slow_tools(model):
    data = duration_rows()
    model.fit(data)
    fast, slow, unseen = model.points([data[1], data[2], dict(data[1], cat="never-seen", harness="never-seen")])
    assert len(fast) == len(slow) == len(unseen) == 200
    assert np.all(np.diff(fast) >= 0) and np.all(np.diff(slow) >= 0)
    assert 0.5 < np.median(fast) < 2 and 50 < np.median(slow) < 200
    assert fast.min() >= 0 and slow.max() <= 3600.0 and np.all(np.isfinite(unseen))


def test_knn_duration_forecasts_from_the_nearest_past_rounds_of_the_same_tool():
    data = [dict(r, samecat=t, dur_ms=round(t * 1000)) for r, t in zip(duration_rows(400), np.tile([1.0, 1.0, 30.0, 30.0], 100))]
    m = KNNDuration(10)
    m.fit(data)
    (near_1, near_30) = m.points([dict(data[0], samecat=1.1), dict(data[0], samecat=29.0)])
    assert np.allclose(near_1, 1.0) and np.allclose(near_30, 30.0)


def test_gbt_duration_puts_capped_rounds_in_their_own_bin():
    m = GBTDuration(0.3, 7, max_iter=5, min_samples_leaf=5)
    m.fit(duration_rows())
    assert m.label(np.array([3600.0]))[0] == m.n_bins - 1
    assert np.all(m.within[-1] == 3600.0)
    assert m.label(np.array([3599.0]))[0] == m.n_bins - 2


def test_time_left_forecast_uses_only_canonical_turn_start_features_and_keeps_the_tail():
    from analysis.dag.session import FEATURES
    from prediction.compare.models.gbt_time_left import CATEGORICAL, NUMERIC, GBTTimeLeft

    assert set(CATEGORICAL + NUMERIC) == set(FEATURES)
    train = [{"harness": "h", "model": None, "first_prompt": i % 2,
              "rem_path_s": 10.0 if i % 2 else 7200.0} for i in range(200)]
    model = GBTTimeLeft(7, 5, 40)
    model.fit(train)
    query = dict(train[0], model="unseen")
    altered = dict(query, rem_path_s=-1, cur_path_s=-1, fut_path_s=-1,
                   rem_calls=-1, session="new session", user="new user")
    slow, fast, unchanged = model.points([query, train[1], altered])
    assert len(slow) == 200 and np.all(np.diff(slow) >= 0)
    assert np.median(slow) > 3600 and np.median(fast) < 20
    np.testing.assert_array_equal(slow, unchanged)
