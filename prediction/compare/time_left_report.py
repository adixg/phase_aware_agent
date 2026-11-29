"""Export full-precision time-left diagnostics from the runner's validation pass."""

import csv
import json
from pathlib import Path

import numpy as np

from prediction.compare import run as runner


def export(folder, name, train, rows, scores, result):
    folder = Path(folder)
    threshold = float(np.quantile([r["rem_path_s"] for r in train if r["turn_idx"] == 0], 0.9))
    long_sessions = {r["session"] for r in rows if r["turn_idx"] == 0 and r["rem_path_s"] >= threshold}
    long_rows = np.array([r["session"] in long_sessions for r in rows])
    report = {
        "fit_tune_turn0_p90_s": threshold,
        "validation_sessions": len({r["session"] for r in rows}),
        "long_sessions": len(long_sessions),
        "long_rows": int(long_rows.sum()),
        "models": {},
    }
    for model, score in scores.items():
        report["models"][model] = {
            **runner.summary("time_left", rows, score),
            "per_turn_crps": runner.per_step("time_left", rows, score, "crps"),
            "long_mean_crps": float(score["crps"][long_rows].mean()),
            "long_mean_ae_median": float(score["ae_median"][long_rows].mean()),
            "long_below_p90": float(score["below_p90"][long_rows].mean()),
        }

    long_validation = [r for r, keep in zip(rows, long_rows) if keep]
    if long_validation:
        tail = {model: {"crps": score["crps"][long_rows]} for model, score in scores.items()}
        report["long_comparisons"] = {
            model: runner.compare("time_left", long_validation, tail[name], tail[model])
            for model in scores if model != name
        }
    report["comparisons"] = {k: result[k] for k in ("vs_baseline", "vs_reference") if k in result}
    (folder / f"{name}.diagnostics.json").write_text(json.dumps(report, indent=2) + "\n")

    with (folder / f"{name}.metrics.csv").open("w", newline="") as fh:
        writer = csv.writer(fh)
        writer.writerow(["model", "metric", "turn", "value"])
        for model, values in report["models"].items():
            for metric, value in values.items():
                if metric == "per_turn_crps":
                    writer.writerows((model, "crps", turn, v) for turn, v in value.items())
                else:
                    writer.writerow((model, metric, "all", value))
    with (folder / f"{name}.actual_vs_predicted.csv").open("w", newline="") as fh:
        writer = csv.writer(fh)
        writer.writerow(["turn", "actual_s", "predicted_p50_s", "long_session"])
        for row, points, is_long in zip(rows, scores[name]["_points"], long_rows):
            writer.writerow([row["turn_idx"], row["rem_path_s"],
                             np.quantile(points, 0.5, method="inverted_cdf"), int(is_long)])
