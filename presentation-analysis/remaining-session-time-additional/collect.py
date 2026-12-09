"""Collect saved validation artifacts and verify that all forecasts scored the same turns."""

import argparse
import csv
import hashlib
import json
from importlib.metadata import version
from pathlib import Path

import numpy as np

from prediction.compare import protocol, run

ROOT = Path(__file__).resolve().parents[2]
OUT = Path(__file__).resolve().parent
ORIGINAL = "gbt_time_left"
CHALLENGERS = ("lightgbm_time_left", "catboost_time_left", "hgb_quantile_time_left")
MODELS = ("turn_index_table", "table_time_left", ORIGINAL, *CHALLENGERS)


def read_scores(root, name):
    path = root / "data/freeinference/compare/time_left" / f"{name}.csv"
    with path.open(newline="") as fh:
        rows = list(csv.DictReader(fh))
    items = {(r["session"], r["day"], int(r["turn"])): r for r in rows}
    if len(items) != len(rows):
        raise ValueError(f"Duplicate row keys in {path}")
    return items


def same_metrics(a, b):
    for key, val in a.items():
        if isinstance(val, dict):
            same_metrics(val, b[key])
        elif not np.isclose(val, b[key], rtol=1e-12, atol=1e-12):
            raise ValueError(f"Shared control changed for {key}: {val} vs {b[key]}")


def collect(original):
    diagnostics_path = original / "presentation-analysis/remaining-session-time/gbt_time_left.diagnostics.json"
    control = json.loads(diagnostics_path.read_text())
    saved = read_scores(original, ORIGINAL)
    keys = sorted(saved)
    rows = [{"session": sid, "day": day, "turn_idx": turn} for sid, day, turn in keys]
    payload = [(*key, saved[key]["actual_s"]) for key in keys]
    long_sessions = {
        sid for sid, day, turn in keys
        if turn == 0 and float(saved[sid, day, turn]["actual_s"]) >= control["fit_tune_turn0_p90_s"]
    }
    long_mask = np.array([r["session"] in long_sessions for r in rows])
    if int(long_mask.sum()) != control["long_rows"] or len(long_sessions) != control["long_sessions"]:
        raise ValueError("Long-session cohort changed")
    original_crps = np.array([float(saved[k]["crps_s"]) for k in keys])
    report = {
        "validation": "retrospective model exploration",
        "windows": {key: [days[0], days[-1]] for key, days in (
            ("fit", protocol.FIT_DAYS), ("tune", protocol.TUNE_DAYS),
            ("retrospective_validation", protocol.VALIDATION_DAYS)
        )},
        "cohort_key_and_rounded_label_sha256": hashlib.sha256(json.dumps(payload).encode()).hexdigest(),
        "turn_counts": {turn: sum(r["turn_idx"] == turn for r in rows) for turn in protocol.STEPS["time_left"]},
        "paired_vs_gbt_precision": "runner CSV CRPS rounded to four decimal places",
        "versions": {package: version(package) for package in ("numpy", "scikit-learn", "lightgbm", "catboost")},
        **{k: control[k] for k in ("fit_tune_turn0_p90_s", "validation_sessions", "long_sessions", "long_rows")},
        "models": {m: control["models"][m] for m in MODELS if m in control["models"]},
        "comparisons": {ORIGINAL: control["comparisons"]},
        "long_comparisons": {ORIGINAL: control["long_comparisons"]},
        "vs_original_gbt": {},
    }
    for name in CHALLENGERS:
        path = ROOT / "data/freeinference/time_left_quantile_diagnostics" / f"{name}.diagnostics.json"
        new = json.loads(path.read_text())
        for field in ("validation_sessions", "long_sessions", "long_rows", "fit_tune_turn0_p90_s"):
            if report[field] != new[field]:
                raise ValueError(f"Cohort changed for {name}: {field}")
        for baseline in MODELS[:2]:
            same_metrics(control["models"][baseline], new["models"][baseline])
        scores = read_scores(ROOT, name)
        if scores.keys() != saved.keys() or any(scores[k]["actual_s"] != saved[k]["actual_s"] for k in keys):
            raise ValueError(f"Scored turn keys or labels changed for {name}")
        current_crps = np.array([float(scores[k]["crps_s"]) for k in keys])
        report["models"][name] = new["models"][name]
        report["comparisons"][name] = new["comparisons"]
        report["long_comparisons"][name] = new["long_comparisons"]
        report["vs_original_gbt"][name] = {
            "all": run.compare("time_left", rows, {"crps": current_crps}, {"crps": original_crps}),
            "long": run.compare("time_left", [r for r, keep in zip(rows, long_mask) if keep],
                                {"crps": current_crps[long_mask]}, {"crps": original_crps[long_mask]}),
        }
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("original_worktree", type=Path)
    args = parser.parse_args()
    report = collect(args.original_worktree)
    with (OUT / "remaining_session_time_additional.json").open("x") as fh:
        json.dump(report, fh, indent=2)
        fh.write("\n")
