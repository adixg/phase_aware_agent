import csv
import math
import os

import numpy as np
import pytest

from analysis.dag import forecast_sigma as S


def test_summary_of_exact_log_normal_spread():
    err = np.array([-1.0, 1.0] * 50)
    s = S.summary(err, np.full(len(err), 0.7))
    assert s["n"] == 100 and s["sigma"] == pytest.approx(1.0) and s["bias"] == pytest.approx(0.0) and s["stated"] == 0.7


def test_log_errors_floor_and_stated_spread():
    row = {"a": "0", "x_p10": str(math.exp(1)), "x_p50": str(math.exp(2)), "x_p90": str(math.exp(1 + S.Z90))}
    err, stated = S.log_errors([row], "a", lambda q: f"x_{q}")
    assert err[0] == pytest.approx(-2.0)                  # an actual of 0 s counts as 1 s
    assert stated[0] == pytest.approx(1.0)


def _write(path, rows):
    with open(path, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def test_run_forms_groups_and_keeps_tune_deciles_on_validation(tmp_path):
    rng = np.random.default_rng(0)
    for week in S.WEEKS:
        os.makedirs(tmp_path / week)
        online, turns, rounds = [], [], []
        for i in range(60):
            tight = i % 2 == 0                            # half the rows: small error and a tight stated spread
            spread = 0.2 if tight else 2.0
            p50 = 100.0
            actual = p50 * math.exp(rng.normal(0, spread))
            pct = {"p10": p50 * math.exp(-1.28 * spread), "p50": p50, "p90": p50 * math.exp(1.28 * spread)}
            online.append({"session": f"s{i}", "turn": str(i % 6), "step": "0", "harness": "h" if tight else "g", "prev1_tool": "",
                           "user_mean_session_s": "5" if tight else "", "actual_s": actual,
                           "actual_later_turns_s": "0" if i % 3 == 0 else "1",
                           **{f"{m}_{q}_s": v for m in ("comb", "p3", "hist") for q, v in pct.items()}})
            turns.append({"turn": str(i % 3), "user_sessions": "3", "harness": "h", "previous_turn_requests": "",
                          "rem_path_s_actual": actual,
                          **{f"rem_path_s_{m}_{q}": v for m in ("model", "base") for q, v in pct.items()}})
            rounds.append({"tool": "Read", "step": "1", "harness": "h", "same_tool_last_s": "", "actual_s": actual,
                           **{f"{m}_{q}_s": v for m in ("model", "base") for q, v in pct.items()}})
        _write(tmp_path / week / "time_left_online.csv", online)
        _write(tmp_path / week / "time_left.csv", turns)
        _write(tmp_path / week / "tool_duration.csv", rounds)
    res = S.run(str(tmp_path))
    comb = res["forecasts"]["time_left_online:comb"]
    assert comb["tune"]["all"]["all"]["n"] == 60
    assert comb["tune"]["harness"]["h"]["sigma"] < comb["tune"]["harness"]["g"]["sigma"]
    deciles = list(comb["validation"]["stated spread decile"].values())     # two spreads only: tied deciles merge
    assert len(deciles) == 2 and deciles[0]["sigma"] < deciles[-1]["sigma"]  # tune's edges put the tight rows first
    assert set(comb["validation"]["LABEL last turn"]) == {"last", "not last"}
