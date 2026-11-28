"""Export published metrics and extend the existing matched-requests slide."""

import csv
import json
from pathlib import Path
import subprocess

import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter
import numpy as np

from prediction.compare import protocol as P


MODELS = {
    "prev_tool_table": "Historical baseline",
    "table_next_tool": "Statistical predictor",
    "softmax_next_tool": "Softmax regression",
    "gbt_next_tool": "GBT",
    "xgb": "XGBoost",
    "catboost_next_tool": "CatBoost",
    "lightgbm_next_tool": "LightGBM",
    "extra_trees_next_tool": "ExtraTrees",
}
FIELDS = ("brier", "top1", "top3", "logloss")
XGB_COMMIT = "22ec56e96eb0a9e24a1f35d5ca0e18c8a6f7ee2c"
XGB_FILE = "experiments/gradient_boosting/results/final_evaluation.json"
# The prior matched audit recovered these four unrounded historical-baseline means.
# Their mean matches the published baseline exactly.
BASELINE_STEPS = (0.7607312891117853, 0.7630536779020631, 0.775589086192201, 0.7807561331243406)
STEM = "next_tool_additional_model_comparison"


def comparison():
    historical = json.loads(subprocess.check_output(["git", "show", f"{XGB_COMMIT}:{XGB_FILE}"]))
    for key, name in MODELS.items():
        if key == "xgb":
            metrics = historical["model_macro"]
            relative = float(np.mean([
                1 - historical["gate"]["steps"][str(step)]["model"]["brier"] / baseline
                for step, baseline in zip(P.STEPS["next_tool"], BASELINE_STEPS)
            ]))
            last_fit, source, commit = "2026-08-15", "published XGBoost", XGB_COMMIT
        else:
            file = Path(P.RESULTS) / "next_tool" / f"{key}.json"
            record = json.loads(file.read_text())
            metrics = record["summary"]
            relative = record.get("vs_baseline", {}).get("reduction", 0.0)
            last_fit, commit = "2026-08-22", record["commit"]
            source = "exploratory extension" if "cohort" in record else "published shared comparison"
        yield {
            "model": name, **{field: metrics[field] for field in FIELDS},
            "relative_brier_improvement_vs_baseline": relative, "fit_through": last_fit,
            "source": source, "commit": commit,
        }


def plot(rows, output):
    # The old two-panel slide omitted the statistical predictor. Keep its four
    # original bars and append the three new models. The CSV includes all eight.
    rows = [row for row in rows if row["model"] != "Statistical predictor"]
    names = [row["model"] for row in rows]
    brier, top1, top3 = np.array([[row[field] for field in FIELDS[:3]] for row in rows]).T
    plt.rcParams.update({"font.family": "DejaVu Sans", "svg.fonttype": "none", "text.color": "#172E43"})
    muted = "#45596B"
    blue, green, orange = "#24738A", "#30785F", "#9C5427"
    fig = plt.figure(figsize=(40 / 3, 7.5), facecolor="white")
    fig.text(.055, .909, "Next-tool prediction on matched requests", fontsize=29, weight="bold")
    fig.text(.056, .848, "24,864 requests  ·  Aug 23–Sep 1, 2026  ·  Previously viewed window", fontsize=14, color=muted)
    left = fig.add_axes([.205, .242, .296, .455])
    right = fig.add_axes([.578, .242, .354, .455], sharey=left)
    y = np.arange(len(names))
    for ax in (left, right):
        ax.set_axisbelow(True)
        ax.grid(axis="x", color="#E2E9EF")
        ax.set_yticks(y, names)
        ax.tick_params(axis="x", length=0, pad=8, labelsize=11, colors=muted)
        ax.tick_params(axis="y", length=0, pad=11, labelsize=12)
        for spine in ax.spines.values():
            spine.set_visible(False)
    left.set_ylim(len(names) - .45, -.55)
    right.tick_params(labelleft=False)
    left.set(xlim=(0, .98), xticks=(0, .2, .4, .6, .8))
    right.set(xlim=(0, .93), xticks=(0, .2, .4, .6, .8))
    right.xaxis.set_major_formatter(PercentFormatter(1))
    left.barh(y, brier, height=.54, color=["#778997", blue, blue, orange, blue, blue, blue])
    for i, value in enumerate(brier):
        left.text(value + .020, i, f"{value:.5f}", va="center", fontsize=12, weight="bold")
    for positions, values, color in ((y - .18, top1, blue), (y + .18, top3, green)):
        right.barh(positions, values, height=.29, color=color)
        for position, value in zip(positions, values):
            right.text(value + .017, position, f"{value:.2%}", va="center", fontsize=10, weight="bold")
    fig.text(.205, .757, "Brier score", fontsize=18, weight="bold")
    fig.text(.205, .714, "Lower is better", fontsize=12, color=muted)
    fig.text(.578, .757, "Top-k accuracy", fontsize=18, weight="bold")
    fig.text(.578, .714, "Higher is better", fontsize=12, color=muted)
    fig.text(.787, .716, "■ Top-1", fontsize=11, color=blue, weight="bold")
    fig.text(.862, .716, "■ Top-3", fontsize=11, color=green, weight="bold")
    fig.text(.056, .126, "Brier and accuracy weight steps 3, 5, 10, and 20 equally.", fontsize=12, color=muted)
    fig.text(.056, .084, "Shared models refit through Aug 22. XGBoost refit through Aug 15.", fontsize=12, color=muted)
    fig.savefig(output / f"{STEM}.png", dpi=300)
    fig.savefig(output / f"{STEM}.svg", metadata={"Date": None})
    plt.close(fig)


if __name__ == "__main__":
    output = Path("presentation-analysis")
    output.mkdir(exist_ok=True)
    rows = list(comparison())
    with (output / f"{STEM}.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    plot(rows, output)
