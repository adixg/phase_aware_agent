"""Render a 16:9 comparison from the saved retrospective evaluation metrics."""

import csv
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

HERE = Path(__file__).resolve().parent
STEM = "remaining_session_time_additional"
NAVY, GOLD, GRAY = "#003057", "#B3A369", "#74879A"
LABELS = ("Historical baseline", "Statistical reference", "Distributional GBT",
          "LightGBM", "CatBoost", "Quantile HGB")
COLORS = (GRAY, NAVY, "#567B9B", GOLD, "#805B30", "#366E66")
MARKERS = ("o", "s", "^", "D", "v", "P")
NOMINAL = (10, 50, 90)

plt.rcParams.update({
    "font.family": "DejaVu Sans", "text.color": NAVY, "axes.labelcolor": NAVY,
    "xtick.color": NAVY, "ytick.color": NAVY, "axes.titlecolor": NAVY,
    "axes.spines.top": False, "axes.spines.right": False, "svg.fonttype": "none",
})


def render(report):
    models = report["models"]
    values = [m["crps"] for m in models.values()]
    fig, (left, right) = plt.subplots(1, 2, figsize=(16, 9), gridspec_kw={"wspace": 0.43})
    fig.subplots_adjust(left=0.18, right=0.94, top=0.72, bottom=0.25)
    fig.text(0.065, 0.90, "Remaining Session Time Prediction", fontsize=34, weight="bold")
    fig.text(0.066, 0.84, "FreeInference  /  Retrospective model exploration  /  Aug 23–Sep 1, 2026", fontsize=16)
    left.set_title("Model Comparison", loc="left", pad=20, fontsize=20, weight="bold")
    bars = left.barh(LABELS, values, color=COLORS, height=0.58)
    left.bar_label(bars, fmt="%.2f s", padding=7, fontsize=13, color=NAVY)
    left.invert_yaxis()
    left.set_xlim(0, max(values) * 1.30)
    left.set_xlabel("CRPS (seconds) · Lower is better", fontsize=13, labelpad=12)
    left.tick_params(axis="y", length=0, labelsize=12, pad=8)
    left.spines["left"].set_visible(False)
    left.grid(axis="x", alpha=0.18)
    left.set_axisbelow(True)

    right.set_title("Predictive Calibration", loc="left", pad=20, fontsize=20, weight="bold")
    right.axhline(0, color="#8593A0", ls="--", lw=1.3)
    for i, (stats, label, color, marker) in enumerate(zip(models.values(), LABELS, COLORS, MARKERS)):
        offsets = np.arange(len(NOMINAL)) + (i - 2.5) * 0.11
        error = [100 * stats[f"below_p{q}"] - q for q in NOMINAL]
        right.scatter(offsets, error, marker=marker, s=70, color=color, label=label, zorder=3)
    right.set(xticks=range(len(NOMINAL)), xticklabels=[f"P{q}" for q in NOMINAL], xlim=(-0.5, 2.5))
    right.set_ylabel("Observed − nominal coverage (pp)", fontsize=13)
    right.grid(axis="y", alpha=0.18)
    right.legend(frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.10), ncol=2, fontsize=9)

    best = min(report["comparisons"], key=lambda name: models[name]["crps"])
    label = LABELS[list(models).index(best)]
    relative = report["comparisons"][best]["vs_reference"]
    reduction, lo, hi = (100 * x for x in (relative["reduction"], *relative["ci"]))
    fig.text(0.066, 0.097, f"{label}  ·  CRPS reduction vs. reference {reduction:+.2f}% "
             f"(95% CI {lo:+.2f}% to {hi:+.2f}%)", fontsize=17, weight="bold")
    fig.text(0.066, 0.052, "CRPS weights turns 0, 1, 2 and 5 equally. Calibration pools all scored turns.",
             fontsize=12)
    for extension in ("png", "svg"):
        fig.savefig(HERE / f"{STEM}.{extension}", dpi=250, facecolor="white")
    plt.close(fig)
    svg = HERE / f"{STEM}.svg"
    svg.write_text("\n".join(line.rstrip() for line in svg.read_text().splitlines()) + "\n")


def export_csv(report):
    with (HERE / f"{STEM}.csv").open("w", newline="") as fh:
        w = csv.writer(fh, lineterminator="\n")
        w.writerow(["model", "cohort", "metric", "turn_or_percentile", "value", "unit"])
        for model, metrics in report["models"].items():
            for metric in ("crps", "ae_median"):
                w.writerow([model, "all", metric, "", metrics[metric], "seconds"])
            for turn, value in metrics["per_turn_crps"].items():
                w.writerow([model, "all", "crps", turn, value, "seconds"])
            for q in NOMINAL:
                covered = 100 * metrics[f"below_p{q}"]
                w.writerow([model, "all", "coverage", q, covered, "percent"])
                w.writerow([model, "all", "coverage_error", q, covered - q, "percentage points"])
            for metric, source in (("crps", "long_mean_crps"), ("ae_median", "long_mean_ae_median")):
                w.writerow([model, "long", metric, "", metrics[source], "seconds"])
            w.writerow([model, "long", "coverage", 90, 100 * metrics["long_below_p90"], "percent"])
        for model in report["comparisons"]:
            groups = {
                "all": {v["against"]: v for v in report["comparisons"][model].values()},
                "long": dict(report["long_comparisons"][model]),
            }
            for cohort, vs_gbt in report["vs_original_gbt"].get(model, {}).items():
                groups[cohort]["gbt_time_left"] = vs_gbt
            for cohort, comparisons in groups.items():
                for against, result in comparisons.items():
                    for metric, value in zip(("crps_reduction", "ci95_lower", "ci95_upper"),
                                             (result["reduction"], *result["ci"])):
                        w.writerow([model, cohort, f"{metric}_vs_{against}", "", 100 * value, "percent"])


if __name__ == "__main__":
    report = json.loads((HERE / f"{STEM}.json").read_text())
    render(report)
    export_csv(report)
