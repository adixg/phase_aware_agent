"""Online combined time-left predictor: the scoring of a forecast made of points, and the gate."""

import numpy as np
import pytest

from analysis.dag import combined_eval as C
from analysis.dag import combined_gates as G
from analysis.replay import timeleft_sidecar as T


def test_crps_of_points_matches_the_hand_calculation_and_the_table_version():
    x = np.array([1000.0, 2000.0, 2000.0, 5000.0])
    assert C.crps_samples(x, 2000) == pytest.approx(250)          # 1000 - 1500 / 2
    assert C.crps_samples(x, 9000) == pytest.approx(5750)
    assert C.crps_samples(np.array([7.0] * 10), 7) == pytest.approx(0)


def test_the_columns_of_one_forecast():
    s = C.stats(np.array([1000.0, 2000.0, 2000.0, 5000.0]), 2000)
    assert s["mean"] == 2500 and (s["p10"], s["p50"], s["p90"]) == (1000, 2000, 5000)
    assert s["cdf_below_actual"] == 0.25 and s["cdf_at_actual"] == 0.75


def test_the_forecast_is_every_rest_point_plus_every_future_point():
    got = T.totals(np.array([1.0, 2.0]), np.array([10.0, 20.0, 30.0]))
    assert sorted(got.tolist()) == [11, 12, 21, 22, 31, 32]


def fake(n_sessions=40, gain=0.1, steps=G.GATE_STEPS):
    out = []
    for s in range(n_sessions):
        for t in steps:
            b = 100.0 + s
            got = {"hist": {"crps": b}, "p3": {"crps": b * (1 - gain / 2)}, "comb": {"crps": b * (1 - gain)}}
            out.append(({"session": f"s{s}", "step": t}, 0.0, 0.0, None, got))
    return out


def test_the_gate_measures_the_relative_reduction_and_its_interval():
    res = C.gate(fake(gain=0.1), "comb", "hist", draws=200)
    assert res["reduction"] == pytest.approx(0.10) and res["ci"][0] == pytest.approx(0.10)
    assert C.gate(fake(gain=0.1), "comb", "p3", draws=50)["reduction"] == pytest.approx(1 - 0.9 / 0.95)


def test_the_rules():
    assert G.MAIN == "comb" and G.BASELINE == "hist" and G.OFFLINE_MIN == 0.05 and G.GATE_STEPS == (0, 1, 2, 5, 10)
    assert G.VALIDATION_DAYS[0] == "2026-08-16" and G.VALIDATION_DAYS[-1] == "2026-08-22"
