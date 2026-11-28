"""The model-comparison harness: windows, configs, metrics, the model interface and the comparison."""

import numpy as np
import pytest

from prediction.compare import metrics as M
from prediction.compare import protocol as P
from prediction.compare import run as R
from prediction.compare.models import KINDS, GBTNextTool, SoftmaxNextTool, TableNextTool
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
    for name in ("softmax_next_tool", "gbt_next_tool"):
        c = R.config(name)
        assert c["kind"] in KINDS and len(c["grid"]) == 6 <= P.MAX_GRID
        R.build(c, c["grid"][0])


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

