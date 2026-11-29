"""Slide charts v2 (light theme, after the team's mockups), from data/slides/v2: L40S step engine, 458K pool, deadline 4x.

  1  attainment vs burstiness (measured CV of inter-arrival times), CPU tier and no CPU tier
  2  attainment vs offered load rho, for smooth / moderate / high burstiness
  3  a busy window: arrivals per minute, and the ready queue under each policy
  4  CDF of normalized completion time R = (C - a) / (D - a); its value at R = 1 is the attainment

    ~/.venvs/viz/bin/python scripts/slides_v2_charts.py OUTDIR
"""

from __future__ import annotations

import collections
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

SRC = Path("data/slides/v2")
BG, PANEL, GRID, TXT, MUT = "#ffffff", "#ffffff", "#e6e6e6", "#151515", "#5f5f5f"
POL = [  # (scheduler names in the runs (either), label, colour, width, style)
    (("FCFS + LRU (vLLM)",), "FCFS (vLLM default)", "#7b8794", 2.0, "-"),
    (("CacheWise",), "CacheWise", "#e4572e", 2.0, "-"),
    (("SRPT (history estimates)",), "SRPT", "#9b51e0", 2.0, "-"),
    (("EDF + LRU",), "EDF", "#2f6fdf", 2.6, "-"),
    (("My EDF (give-up + backfill)", "My EDF (give-up + backfill), sigma 1.6"), "Your EDF (real forecasts)", "#0e9fb5", 2.6, "-"),
    (("My EDF (give-up + backfill), perfect forecasts",), "Your EDF, perfect forecasts (oracle)", "#29a35a", 2.6, "-"),
]
TIERS = [("CPU tier 3.2x, shared link", "with a CPU tier (KV offloading)"), ("recompute", "no CPU tier (vLLM default)")]
TRACE = {"fi": "FreeInference", "co": "Copilot agent traces"}


def style():
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 13, "figure.facecolor": BG, "axes.facecolor": PANEL,
                         "axes.edgecolor": GRID, "axes.labelcolor": TXT, "xtick.color": MUT, "ytick.color": MUT,
                         "text.color": TXT, "axes.spines.top": False, "axes.spines.right": False,
                         "axes.titleweight": "bold", "axes.titlesize": 14, "axes.titlecolor": TXT, "legend.labelcolor": TXT})


def rows(tr, kind):
    out = []
    for f in (SRC / f"{tr}_{kind}.jsonl", SRC / f"s_{tr}_{kind}.jsonl"):
        if f.exists():
            out += [json.loads(l) for l in open(f)]
    return out


def pooled(rs, key):
    g = collections.defaultdict(lambda: [0.0, 0])
    for r in rs:
        k = key(r)
        g[k][0] += r["attainment"] * r["turns"]
        g[k][1] += r["turns"]
    return {k: 100 * a / n for k, (a, n) in g.items() if n}


def finish(ax, ylabel=True):
    ax.grid(axis="y", color=GRID, lw=1)
    ax.set_ylim(0, 103)
    ax.set_yticks([0, 25, 50, 75, 100])
    ax.set_yticklabels(["0%", "25%", "50%", "75%", "100%"])
    if not ylabel:
        ax.tick_params(axis="y", labelleft=False)


def pols(tr):
    """The policies drawn for a trace: Copilot has no trained predictor, so no 'real forecasts' line there."""
    return [p for p in POL if not (tr == "co" and p[1].startswith("Your EDF (real"))]


NOTE = {"fi": "", "co": "\nNo trained predictor for this trace, so Your EDF is shown with perfect forecasts only."}


def legend(fig, tr, y=0.865):
    ps = pols(tr)
    handles = [plt.Line2D([], [], color=c, lw=w, ls=s, marker="o", ms=5) for _, _, c, w, s in ps]
    fig.legend(handles, [l for _, l, _, _, _ in ps], loc="upper center", ncol=4, bbox_to_anchor=(0.5, y),
               frameon=False, fontsize=11.5)


def header(fig, title, sub):
    fig.suptitle(title, x=0.05, y=0.975, ha="left", fontsize=20, fontweight="bold", color=TXT)
    fig.text(0.05, 0.94, sub, ha="left", va="top", fontsize=12.5, color=MUT)


def chart_burst(tr, cv, out):
    data = pooled(rows(tr, "burst"), lambda r: (r["tier"], r["scheduler"], r["burst"]))
    bursts = [1.0, 2.0, 4.0, 8.0, 16.0]
    xs = [cv[f"{tr}:{int(b)}"] for b in bursts]
    fig, axes = plt.subplots(1, 2, figsize=(16, 9), dpi=100)
    for ax, (tier, tname) in zip(axes, TIERS):
        for names, label, c, w, s in pols(tr):
            ys = [next((data[(tier, n, b)] for n in names if (tier, n, b) in data), None) for b in bursts]
            if any(y is not None for y in ys):
                ax.plot(xs, ys, s, color=c, lw=w, marker="o", ms=6)
        ax.set_title(tname, loc="left")
        ax.set_xlabel("burstiness: coefficient of variation of inter-arrival times")
        ax.set_xticks(xs)
        ax.set_xticklabels([f"{x:.2f}" for x in xs])
        finish(ax, ylabel=ax is axes[0])
    axes[0].set_ylabel("SLO attainment (sessions on time)")
    header(fig, f"{TRACE[tr]}: SLO attainment vs request burstiness",
           "L40S (vLLM-validated step engine), real 458K-token KV pool, load 0.9, deadline 4x each session's own time. "
           "CV 1 = Poisson-like." + NOTE[tr])
    legend(fig, tr)
    fig.subplots_adjust(top=0.76, left=0.07, right=0.98, bottom=0.11, wspace=0.08)
    fig.savefig(out, facecolor=BG)
    plt.close(fig)


def chart_load(tr, cv, out):
    data = pooled(rows(tr, "load"), lambda r: (r["tier"], r["scheduler"], r["burst"], r["load"]))
    loads = [0.3, 0.5, 0.7, 0.9, 1.1, 1.3]
    fig, axes = plt.subplots(2, 3, figsize=(16, 9), dpi=100, sharex=True, sharey=True)
    for i, (tier, tname) in enumerate(TIERS):
        for j, (b, bname) in enumerate(((1.0, "smooth"), (4.0, "moderately bursty"), (16.0, "highly bursty"))):
            ax = axes[i][j]
            for names, label, c, w, s in pols(tr):
                ys = [next((data[(tier, n, b, l)] for n in names if (tier, n, b, l) in data), None) for l in loads]
                if any(y is not None for y in ys):
                    ax.plot(loads, ys, s, color=c, lw=w, marker="o", ms=5)
            ax.set_title(f"{bname} (CV {cv[f'{tr}:{int(b)}']:.1f}), {tname.split(' (')[0]}", loc="left", fontsize=12.5)
            ax.set_xticks(loads)
            finish(ax, ylabel=j == 0)
    for ax in axes[:, 0]:
        ax.set_ylabel("SLO attainment")
    fig.supxlabel("offered load rho = arrival rate x GPU work per session / GPU capacity", color=TXT, fontsize=13)
    header(fig, f"{TRACE[tr]}: SLO attainment vs offered GPU load",
           "L40S (vLLM-validated step engine), real 458K-token KV pool, deadline 4x. Top: with a CPU tier; bottom: no CPU tier." + NOTE[tr])
    legend(fig, tr, y=0.875)
    fig.subplots_adjust(top=0.77, left=0.06, right=0.985, bottom=0.1, hspace=0.3, wspace=0.05)
    fig.savefig(out, facecolor=BG)
    plt.close(fig)


def chart_series(s, out):
    fig, (a1, a2) = plt.subplots(2, 1, figsize=(16, 9), dpi=100, sharex=True, gridspec_kw={"height_ratios": [1, 1.4]})
    mins = [k * s["every"] / 60 for k in range(len(s["arrivals"]))]
    a1.bar(mins, s["arrivals"], width=0.8 * s["every"] / 60, color="#2f6fdf")
    a1.set_ylabel("sessions arriving\nper minute")
    a1.grid(axis="y", color=GRID)
    a1.set_title("A. Incoming agent sessions", loc="left")
    names = {"EDF + LRU": ("EDF", "#2f6fdf"), "My EDF (give-up + backfill), perfect forecasts": ("Your EDF, perfect forecasts", "#29a35a"),
             "FCFS + LRU (vLLM)": ("FCFS (vLLM default)", "#7b8794")}
    for p, recs in s["policies"].items():
        label, c = names[p]
        x = [(r[0] - s["start"]) / 60 for r in recs]
        a2.plot(x, [r[1] for r in recs], "-", color=c, lw=2.4, label=f"{label}: requests waiting")
        a2.plot(x, [r[2] for r in recs], "--", color=c, lw=1.6, label=f"{label}: running for sessions already late")
    a2.set_ylabel("requests")
    a2.set_xlabel("minutes")
    a2.grid(axis="y", color=GRID)
    a2.set_title("B. Ready queue, and GPU slots spent on sessions that already missed their deadline", loc="left")
    a2.legend(frameon=False, fontsize=11, ncol=2, loc="upper left")
    header(fig, f"{TRACE[s['trace']]} {s['day']}: arrivals and the GPU queue in the busiest {len(mins) * s['every'] / 3600:.0f} hours",
           "L40S step engine, 458K pool with a CPU tier, bursty arrivals (x4), load 0.9, deadline 4x. Same arrivals for every policy.")
    fig.subplots_adjust(top=0.86, left=0.08, right=0.98, bottom=0.08, hspace=0.25)
    fig.savefig(out, facecolor=BG)
    plt.close(fig)


def chart_cdf(cdf, tr, out):
    fig, axes = plt.subplots(1, 2, figsize=(16, 9), dpi=100)
    for ax, (tier, tname) in zip(axes, TIERS):
        for names, label, c, w, s in pols(tr):
            vals = next((cdf[f"{tr}|{tier}|{n}"] for n in names if f"{tr}|{tier}|{n}" in cdf), None)
            if not vals:
                continue
            v = sorted(vals)
            ax.plot(v, [100 * (k + 1) / len(v) for k in range(len(v))], s, color=c, lw=w)
        ax.axvline(1.0, color=TXT, lw=1.2, ls=(0, (5, 4)))
        ax.text(1.03, 4, "deadline (R = 1):\nattainment = height here", fontsize=11, color=TXT)
        ax.set_xlim(0, 3)
        ax.set_xlabel("normalized completion time R = (completion - arrival) / (deadline - arrival)")
        ax.set_title(tname, loc="left")
        finish(ax, ylabel=ax is axes[0])
    axes[0].set_ylabel("share of sessions finished by R")
    header(fig, f"{TRACE[tr]}: CDF of normalized session completion time",
           "L40S step engine, 458K pool, load 0.9, smooth arrivals, deadline 4x. Left of the dashed line = on time." + NOTE[tr])
    legend(fig, tr)
    fig.subplots_adjust(top=0.76, left=0.07, right=0.98, bottom=0.11, wspace=0.08)
    fig.savefig(out, facecolor=BG)
    plt.close(fig)


def main():
    out = Path(sys.argv[1] if len(sys.argv) > 1 else "data/slides/v2/fig")
    out.mkdir(parents=True, exist_ok=True)
    style()
    cv = json.load(open(SRC / "cv.json"))
    for tr in ("fi", "co"):
        if (SRC / f"{tr}_burst.jsonl").exists():
            chart_burst(tr, cv, out / f"1_{tr}_burstiness.png")
        if (SRC / f"{tr}_load.jsonl").exists():
            chart_load(tr, cv, out / f"2_{tr}_offered_load.png")
    if (SRC / "series.json").exists():
        chart_series(json.load(open(SRC / "series.json")), out / "3_fi_arrivals_queue.png")
    if (SRC / "cdf.json").exists():
        cdf = json.load(open(SRC / "cdf.json"))
        for tr in ("fi", "co"):
            chart_cdf(cdf, tr, out / f"4_{tr}_completion_cdf.png")
    print("\n".join(sorted(str(p) for p in out.glob("*.png"))))


if __name__ == "__main__":
    main()
