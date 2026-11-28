"""Per-row scores, computed the same way for every model.

next_tool (a probability for each of the 17 classes):
  brier      sum over the classes of (p - outcome)^2; a uniform guess scores 0.941, a perfect one 0
  logloss    -log p(actual), with p floored at 1e-6
  top1/top3  1 if the actual class is the most likely / among the three most likely
  p_actual   the probability given to what happened (calibration is read from it in summaries)

tool_duration, time_left (a forecast given as points: samples or evenly spaced percentiles, equal weight):
  crps       E|X - y| - E|X - X'| / 2 over the points, in seconds; for a single point it is the absolute error
  ae_median  |median - y|, in seconds
  below_p10, below_p50, below_p90   1 if the actual is below that percentile (calibrated: 10%, 50%, 90% of rows)
"""

from __future__ import annotations

import numpy as np

N_CLASSES = 17


def next_tool(P: np.ndarray, y: np.ndarray) -> dict:
    """P: rows x 17 probabilities (each row sums to 1); y: the actual class index per row."""
    P = np.asarray(P, dtype=float)
    y = np.asarray(y, dtype=int)
    rows = np.arange(len(y))
    onehot = np.zeros_like(P)
    onehot[rows, y] = 1
    p_actual = P[rows, y]
    rank = (P > p_actual[:, None]).sum(axis=1)
    return {"brier": ((P - onehot) ** 2).sum(axis=1), "logloss": -np.log(np.maximum(p_actual, 1e-6)),
            "top1": (rank == 0).astype(float), "top3": (rank < 3).astype(float), "p_actual": p_actual}


def crps_points(x: np.ndarray, y: float) -> float:
    x = np.sort(np.asarray(x, dtype=float))
    n = len(x)
    i = np.arange(1, n + 1)
    return float(np.abs(x - y).mean() - np.sum((2 * i - n - 1) * x) / n ** 2)


def time(points: list[np.ndarray], y) -> dict:
    """points: one array per row; y: the actual seconds per row."""
    crps, ae, b10, b50, b90 = [], [], [], [], []
    for x, t in zip(points, y):
        x = np.sort(np.asarray(x, dtype=float))
        p10, p50, p90 = np.quantile(x, (0.1, 0.5, 0.9), method="inverted_cdf")
        crps.append(crps_points(x, t))
        ae.append(abs(p50 - t))
        b10.append(float(t < p10))
        b50.append(float(t < p50))
        b90.append(float(t < p90))
    return {"crps": np.array(crps), "ae_median": np.array(ae), "below_p10": np.array(b10), "below_p50": np.array(b50),
            "below_p90": np.array(b90)}


def calibration_error(p_actual_top: np.ndarray, hit: np.ndarray, bins: int = 10) -> float:
    """Expected calibration error of the top class: in bins of its stated probability, the gap between that probability
    and how often it was right, weighted by the bin's share of rows."""
    edges = np.linspace(0, 1, bins + 1)
    idx = np.clip(np.digitize(p_actual_top, edges) - 1, 0, bins - 1)
    err = 0.0
    for b in range(bins):
        m = idx == b
        if m.any():
            err += m.mean() * abs(p_actual_top[m].mean() - hit[m].mean())
    return float(err)


def marginal_points(m, n: int = 200, scale: float = 1.0) -> np.ndarray:
    """Evenly spaced percentiles, at (k + 0.5) / n, of a table model's distribution (a Marginal), times `scale`."""
    total = m.mass[-1]
    cum = np.array(m.mass[1:]) / total
    values = np.array(m.values, dtype=float)
    idx = np.minimum(np.searchsorted(cum, (np.arange(n) + 0.5) / n, side="left"), len(values) - 1)
    return values[idx] * scale
