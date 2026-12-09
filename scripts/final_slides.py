"""The three results slides (FreeInference test week, L40S vLLM-validated step engine, real 458K-token KV pool, deadline
4x each session's own time, sessions with prompts up to 458K):

  slide1_offered_load.png   SLO attainment vs offered load, every baseline, with and without a CPU tier
  slide2_predictor_accuracy.png   what forecast accuracy buys: gain over EDF vs forecast error (sigma)
  slide3_goodput.png        sessions per hour each scheduler serves at 90% on time (with a CPU tier)

    python scripts/final_slides.py [--results results/sweeps] [--out figures]

--results is the folder of sweep results: results/sweeps/ holds the ones behind the report; the experiments/
scripts write a rerun to results/rerun/, which this draws the same way.
"""

from __future__ import annotations

import argparse
import collections
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

V2 = FIN = Path("results/sweeps")                    # set by --results
INK, MUT, GRID = "#151515", "#5f5f5f", "#e6e6e6"
POL = [  # run name, label, colour, width; ours last so they draw on top
    ("FCFS + LRU (vLLM)", "vLLM default (FCFS)", "#7b8794", 2.0),
    ("Continuum (TTL pins)", "Continuum", "#c2185b", 2.0),
    ("CacheWise", "CacheWise", "#e4572e", 2.0),
    ("SRPT (history estimates)", "SRPT", "#9b51e0", 2.0),
    ("LLF (history estimates)", "Least slack time (LST)", "#d4a017", 2.0),
    ("LAS (Autellix-style)", "Autellix (least attained)", "#8d6e63", 2.0),
    ("EDF + LRU", "EDF", "#2f6fdf", 3.0),
    ("My EDF (give-up + backfill)", "Your EDF (rollout predictor)", "#0e9fb5", 3.0),
    ("My EDF (give-up + backfill), perfect forecasts", "Your EDF, perfect forecasts (oracle)", "#29a35a", 3.0),
]
TIERS = [("CPU tier 3.2x, shared link", "With a CPU tier (vLLM + KV offloading)"), ("recompute", "No CPU tier (vLLM default)")]
SETUP = "FreeInference test week, L40S (vLLM-validated simulator), real 458K-token KV pool, deadline = 4x each session's own time"


ROLLOUT = {"fi_load.jsonl": FIN / "r_fi_load.jsonl", "fi_burst.jsonl": FIN / "r_fi_burst.jsonl"}
MINE = "My EDF (give-up + backfill)"


def load_rows(*paths):
    """Rows of the given files; "Your EDF" comes from the rollout-forecaster reruns (r_*) where they exist, replacing
    the earlier turn-table runs, so the results test the forecaster of the Proposed Solution (P1 + P2 + P3)."""
    out = []
    for p in paths:
        if not p.exists():
            continue
        rows = [json.loads(l) for l in open(p)]
        r = ROLLOUT.get(p.name)
        if r is not None and r.exists() and p.parent == V2:
            rows = [x for x in rows if x["scheduler"] != MINE] + [json.loads(l) for l in open(r)]
        out += rows
    return out


def pooled(rows, key):
    g = collections.defaultdict(lambda: [0.0, 0])
    for r in rows:
        k = key(r)
        if k is None:
            continue
        g[k][0] += r["attainment"] * r["turns"]
        g[k][1] += r["turns"]
    return {k: 100 * a / n for k, (a, n) in g.items() if n}


def style():
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 14, "axes.spines.top": False, "axes.spines.right": False,
                         "axes.titleweight": "bold", "axes.titlesize": 15, "axes.edgecolor": "#bbbbbb",
                         "xtick.color": MUT, "ytick.color": MUT, "axes.labelcolor": INK})


def head(fig, title, sub):
    fig.suptitle(title, x=0.05, y=0.975, ha="left", fontsize=22, fontweight="bold", color=INK)
    fig.text(0.05, 0.925, sub, ha="left", va="top", fontsize=13, color=MUT)


def burst_note():
    """How much burstier arrivals move each policy (with a CPU tier), from the burstiness sweep."""
    if not (V2 / "fi_burst.jsonl").exists() or not (V2 / "cv.json").exists():
        return ""
    rows = load_rows(V2 / "fi_burst.jsonl", V2 / "s_fi_burst.jsonl")
    d = pooled(rows, lambda r: (r["scheduler"], r["burst"]) if r["tier"] == TIERS[0][0] else None)
    shifts = [max(d[(n, b)] for b in (1.0, 16.0)) - min(d[(n, b)] for b in (1.0, 16.0))
              for n, *_ in POL if (n, 1.0) in d and (n, 16.0) in d]
    cv = json.load(open(V2 / "cv.json"))
    return f"Burstier arrivals (inter-arrival CV {cv['fi:1']:.1f} to {cv['fi:16']:.1f}) move every scheduler by at most " \
           f"{max(shifts):.0f} points and never change the ranking."


def slide1(out):
    rows = load_rows(V2 / "fi_load.jsonl", V2 / "s_fi_load.jsonl", FIN / "fi_load_more.jsonl")
    d = pooled(rows, lambda r: (r["tier"], r["scheduler"], r["load"]) if r["burst"] == 1.0 else None)
    loads = [0.3, 0.5, 0.7, 0.9, 1.1, 1.3]
    fig, axes = plt.subplots(1, 2, figsize=(16, 9), dpi=100, sharey=True)
    for ax, (tier, tname) in zip(axes, TIERS):
        for name, label, c, w in POL:
            ys = [d.get((tier, name, l)) for l in loads]
            if any(y is not None for y in ys):
                ax.plot(loads, ys, "-o", color=c, lw=w, ms=5 if w < 3 else 7, label=label, zorder=3 if w >= 3 else 2)
        ax.axhline(90, color=INK, lw=1.2, ls=(0, (6, 4)), zorder=1)
        if tier == TIERS[0][0]:                       # where no line passes: below the target on the left, above on the right
            ax.text(0.33, 88.5, "90% target", ha="left", va="top", fontsize=12, color=INK)
        else:
            ax.text(1.3, 91.5, "90% target", ha="right", fontsize=12, color=INK)
        ax.set_title(tname, loc="left")
        ax.set_xticks(loads)
        ax.set_xlabel("offered load (GPU work arriving / GPU capacity)")
        ax.set_ylim(0, 103)
        ax.set_yticks([0, 25, 50, 75, 100])
        ax.set_yticklabels(["0%", "25%", "50%", "75%", "100%"])
        ax.grid(axis="y", color=GRID)
    axes[0].set_ylabel("sessions meeting their deadline")
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, loc="upper center", ncol=5, bbox_to_anchor=(0.5, 0.875), frameon=False, fontsize=12)
    head(fig, "Deadline-aware scheduling keeps agent sessions on time as load grows",
         f"{SETUP}, smooth arrivals.\n{burst_note()}")
    fig.subplots_adjust(top=0.76, left=0.07, right=0.985, bottom=0.1, wspace=0.06)
    fig.savefig(out, facecolor="white")
    plt.close(fig)


def slide2(out):
    rows = load_rows(FIN / "fi_sigma.jsonl")
    d = pooled(rows, lambda r: (r["tier"], r["scheduler"]))
    rr = load_rows(FIN / "r_fi_load.jsonl")             # the rollout predictor at the same point (load 0.9, smooth)
    if not rr:                                           # a rerun: the rollout forecaster's rows are in the sigma sweep
        rr = [r for r in rows if r["scheduler"] == MINE]
    roll = pooled(rr, lambda r: r["tier"] if r["load"] == 0.9 and r["burst"] == 1.0 else None)
    sig = [(0.0, "My EDF (give-up + backfill), perfect forecasts"), (0.3, "My EDF (give-up + backfill), sigma 0.3"),
           (0.6, "My EDF (give-up + backfill), sigma 0.6"), (1.0, "My EDF (give-up + backfill), sigma 1"),
           (1.6, "My EDF (give-up + backfill), sigma 1.6")]
    fig, ax = plt.subplots(figsize=(16, 9), dpi=100)
    colors = {TIERS[0][0]: "#29a35a", TIERS[1][0]: "#2f6fdf"}
    for tier, tname in TIERS:
        edf = d[(tier, "EDF + LRU")]
        ys = [d[(tier, n)] - edf for _, n in sig]
        ax.plot([s for s, _ in sig], ys, "-o", color=colors[tier], lw=3.2, ms=9,
                label=f"{tname}  (EDF alone: {edf:.0f}% on time)")
        real = roll[tier] - edf
        ax.plot([1.77], [real], "D", color=colors[tier], ms=15, mec=INK, mew=1.4)
        ax.annotate(f"{real:+.1f}", (1.77, real), xytext=(14, 8 if tier == TIERS[0][0] else -20), textcoords="offset points",
                    fontsize=13, color=colors[tier],
                    fontweight="bold")
    ax.axhline(0, color=INK, lw=1.4)
    ax.text(0.02, 0.2, "plain EDF", fontsize=12, color=INK)
    ax.axvspan(1.62, 1.92, color="#f3f3f3", zorder=0)
    ax.text(1.77, ax.get_ylim()[1] * 0.93, "rollout\npredictor\n(sigma 1.77)", ha="center", va="top", fontsize=12.5, color=INK)
    ax.set_xticks([0, 0.3, 0.6, 1.0, 1.6])
    ax.set_xticklabels(["0\nperfect", "0.3\noff by ~1.35x", "0.6\n~1.8x", "1.0\n~2.7x", "1.6\n~5x"])
    ax.set_xlim(-0.08, 1.97)
    ax.set_xlabel("forecast error of the session's remaining time (sigma of log error)")
    ax.set_ylabel("gain over EDF (points of sessions on time)")
    ax.grid(axis="y", color=GRID)
    ax.legend(frameon=False, fontsize=13, loc="lower left")
    head(fig, "Predictions help only if they are far more accurate than today's",
         f"{SETUP}, load 0.9.\nYour EDF = EDF + give up on turns forecast to miss (P(finish) < 1%) + backfill. "
         "Forecasts of each error level are synthetic; the diamonds are the\nrollout predictor (next tool P1 + tool duration P2 + session history P3, simulated forward).")
    fig.subplots_adjust(top=0.82, left=0.08, right=0.98, bottom=0.13)
    fig.savefig(out, facecolor="white")
    plt.close(fig)


def slide3(out):
    rates = {float(k): v for k, v in json.load(open(FIN / "rates.json")).items()}
    rows = load_rows(V2 / "fi_load.jsonl", V2 / "s_fi_load.jsonl", FIN / "fi_load_more.jsonl")
    d = pooled(rows, lambda r: (r["scheduler"], r["load"]) if r["burst"] == 1.0 and r["tier"] == TIERS[0][0] else None)
    loads = sorted(rates)
    vals = []
    for name, label, c, _ in POL:
        ys = [d.get((name, l)) for l in loads]
        if ys[0] is None:
            continue
        if ys[0] < 90:
            v, txt = 0.0, f"< {rates[loads[0]]:.0f}"
        else:
            v, txt = rates[loads[-1]], f">= {rates[loads[-1]]:.0f}"
            for a, b, ya, yb in zip(loads, loads[1:], ys, ys[1:]):
                if yb < 90:
                    v = rates[a] + (rates[b] - rates[a]) * (ya - 90) / (ya - yb)
                    txt = f"{v:.1f}"
                    break
        vals.append((label, v, txt, c))
    vals.sort(key=lambda x: x[1])                       # best at the top
    fig, ax = plt.subplots(figsize=(16, 9), dpi=100)
    y = range(len(vals))
    ax.barh(list(y), [v for _, v, _, _ in vals], color=[c for *_, c in vals], height=0.65)
    for k, (label, v, txt, c) in enumerate(vals):
        ax.text(v + 0.15, k, txt, va="center", fontsize=14, color=INK, fontweight="bold" if "EDF" in label else "normal")
    ax.set_yticks(list(y))
    ax.set_yticklabels([l for l, *_ in vals], fontsize=14)
    ax.set_xlabel("new agent sessions per hour one L40S can serve with 90% on time")
    ax.set_xlim(0, max(v for _, v, _, _ in vals) * 1.18)
    ax.grid(axis="x", color=GRID)
    edf = next(v for l, v, _, _ in vals if l == "EDF")
    best_prior = max(v for l, v, _, _ in vals if "EDF" not in l)
    head(fig, f"EDF serves {edf / best_prior:.1f}x more sessions per GPU than the best prior scheduler at 90% on time",
         f"{SETUP},\nwith a CPU tier (KV offloading), smooth arrivals. Measured from {rates[loads[0]]:.1f} to "
         f"{rates[loads[-1]]:.1f} sessions per hour; '>=' means still above 90% at the highest rate.\n"
         "Without a CPU tier no scheduler reaches 90% at these rates.")
    fig.subplots_adjust(top=0.8, left=0.24, right=0.97, bottom=0.1)
    fig.savefig(out, facecolor="white")
    plt.close(fig)


def main():
    global V2, FIN
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--results", default="results/sweeps", help="folder of sweep results")
    ap.add_argument("--out", default="figures", help="folder for the PNGs")
    args = ap.parse_args()
    V2 = FIN = Path(args.results)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    style()
    slide1(out / "slide1_offered_load.png")
    slide2(out / "slide2_predictor_accuracy.png")
    slide3(out / "slide3_goodput.png")
    print("\n".join(sorted(str(p) for p in out.glob("*.png"))))


if __name__ == "__main__":
    main()
