"""The smoothed-table models (the existing predictors and their baselines) behind the comparison's common interface."""

from __future__ import annotations

import numpy as np

from prediction.compare.metrics import marginal_points
from prediction.predictor.duration_baseline import DurationForecaster
from prediction.predictor.session_baseline import SessionTimeForecaster
from prediction.predictor.tool_baseline import ToolForecaster

N_POINTS = 200


class TableNextTool:
    """Settings: levels (the chain after the step bucket), strength. ("cat",) is the previous-tool baseline."""
    task = "next_tool"

    def __init__(self, levels, strength):
        self.levels, self.strength = tuple(levels), strength

    def fit(self, rows):
        self.m = ToolForecaster(rows, self.levels, self.strength)

    def proba(self, rows) -> np.ndarray:
        return np.array([self.m.proba(r) for r in rows])


class TableDuration:
    """Settings: levels (the chain, starting with the tool category), strength. ("cat",) is the category baseline."""
    task = "tool_duration"

    def __init__(self, levels, strength):
        self.levels, self.strength = tuple(levels), strength

    def fit(self, rows):
        self.m = DurationForecaster(rows, self.levels, self.strength)

    def points(self, rows) -> list[np.ndarray]:
        return [marginal_points(self.m.marginal(r), N_POINTS, 1 / 1000) for r in rows]


class TableTimeLeft:
    """Settings: levels (the chain after the turn index), strength. () is the turn-index baseline."""
    task = "time_left"

    def __init__(self, levels, strength):
        self.levels, self.strength = tuple(levels), strength

    def fit(self, rows):
        self.m = SessionTimeForecaster(rows, self.levels, self.strength)

    def points(self, rows) -> list[np.ndarray]:
        return [marginal_points(self.m.marginal(r, "rem_path_s"), N_POINTS) for r in rows]
