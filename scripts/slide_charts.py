"""Charts for the slides, from the step-engine sweeps (data/slides/run.sh) and the forecaster exports (data/herfc).

    ~/.venvs/viz/bin/python scripts/slide_charts.py OUTDIR

Writes OUTDIR/*.png (1600 x 900): % on time vs load and vs deadline strictness for each trace, % on time vs forecast
error, the forecasters' accuracy, and the simulator against real vLLM.
"""

from __future__ import annotations

import collections
import json
import math
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

POLICIES = [  # (name in the runs, label, colour, line width, style)
    ("EDF + LRU", "EDF (ours)", "#2f6fdf", 3.2, "-"),
    ("CacheWise", "CacheWise", "#e4572e", 2.0, "-"),
    ("Continuum (TTL pins)", "Continuum", "#9b51e0", 2.0, "-"),
    ("FCFS + LRU (vLLM)", "vLLM default (FCFS)", "#5d6d7e", 2.0, "-"),
    ("LLF (history estimates)", "Least slack first", "#d4a017", 2.0, "-"),
    ("LLF (true remaining)", "Least slack, true remaining", "#8d6e63", 2.0, "-"),
    ("LAS (Autellix-style)", "Least attained (Autellix)", "#17a2b8", 2.0, "-"),
    ("EDF + oracle give-up", "EDF + give-up, perfect forecast", "#29a35a", 2.0, "-"),
]
POOLS = [(229000.0, "229K-token pool"), (457824.0, "458K-token pool (full L40S)")]
GPU, ENG = "L40S", "Validated L40S step engine"     # main --h200 switches these
TIERS = [("recompute", "no CPU tier (recompute)"), ("CPU tier 3.2x, shared link", "CPU tier 3.2x")]
INK, MUT = "#151515", "#666666"
TRACE = {"fi": "FreeInference (test week)", "co": "Copilot agent traces"}


def style():
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 13, "axes.spines.top": False,
                         "axes.spines.right": False, "axes.titleweight": "bold", "axes.titlesize": 14})


def pooled(rows, key):
    """% on time pooled over days (weighted by turns), keyed by key(row)."""
    g = collections.defaultdict(lambda: [0.0, 0])
    for r in rows:
        k = key(r)
        g[k][0] += r["attainment"] * r["turns"]
        g[k][1] += r["turns"]
    return {k: 100 * a / n for k, (a, n) in g.items() if n}


def grid(rows, x_field, xs_label, title, subtitle, out, xmap=None, xticks=None, logx=False):
    """% on time against x_field (mapped through xmap, e.g. load -> sessions per hour), 2x2 of pool x CPU tier,
    with the 90% target the SLO literature reports against (DistServe, SLOs-Serve)."""
    fig, axes = plt.subplots(2, 2, figsize=(16, 9), dpi=100, sharex=True, sharey=True)
    xmap = xmap or {}
    data = pooled(rows, lambda r: (r["kv"], r["tier"], r["scheduler"], r["burst"], xmap.get(r[x_field], r[x_field])))
    xs = sorted({xmap.get(r[x_field], r[x_field]) for r in rows})
    for i, (kv, kv_name) in enumerate(POOLS):
        for j, (tier, tier_name) in enumerate(TIERS):
            ax = axes[j][i]
            for name, label, color, lw, _ in POLICIES:
                for burst, ls in ((1.0, "-"), (4.0, "--")):
                    ys = [data.get((kv, tier, name, burst, x)) for x in xs]
                    if any(y is not None for y in ys):
                        ax.plot(xs, ys, ls, color=color, lw=lw if burst == 1.0 else lw * 0.7, alpha=1 if burst == 1.0 else 0.75,
                                label=label if (burst == 1.0 and i == 0 and j == 0) else None, marker="o" if burst == 1.0 else None, ms=4)
            ax.set_title(f"{kv_name}, {tier_name}", loc="left")
            ax.axhline(90, color=INK, lw=1.2, ls=(0, (6, 4)), zorder=0)
            ax.text(xs[-1], 91.5, "90% target", fontsize=10.5, color=INK, va="bottom", ha="right")
            if logx:
                ax.set_xscale("log")
            if xticks:
                ax.set_xticks([t for t, _ in xticks])
                ax.set_xticklabels([lab for _, lab in xticks])
                ax.minorticks_off()
            ax.set_ylim(0, 102)
            ax.grid(axis="y", color="#e5e5e5")
            if j == 1:
                ax.set_xlabel(xs_label)
            if i == 0:
                ax.set_ylabel("% of sessions on time")
    handles, labels = axes[0][0].get_legend_handles_labels()
    handles += [plt.Line2D([], [], color=MUT, ls="-", lw=2), plt.Line2D([], [], color=MUT, ls="--", lw=1.5)]
    labels += ["smooth arrivals", "bursty arrivals (4x)"]
    fig.legend(handles, labels, loc="upper center", ncol=5, bbox_to_anchor=(0.5, 0.915), frameon=False, fontsize=11.5)
    fig.suptitle(title, x=0.06, y=0.985, ha="left", fontsize=20, fontweight="bold", color=INK)
    fig.text(0.06, 0.935, subtitle, ha="left", fontsize=12.5, color=MUT)
    fig.subplots_adjust(left=0.06, right=0.985, top=0.8, bottom=0.08, hspace=0.25, wspace=0.06)
    fig.savefig(out, facecolor="white")
    plt.close(fig)


def goodput(rows, xmap, title, out):
    """The SLO literature's goodput: the highest arrival rate at which >= 90% of sessions meet their deadline (linear
    between the measured rates), smooth arrivals, per scheduler and memory configuration."""
    data = pooled(rows, lambda r: (r["kv"], r["tier"], r["scheduler"], r["burst"], xmap[r["load"]]))
    xs = sorted(set(xmap.values()))
    fig, ax = plt.subplots(figsize=(16, 9), dpi=100)
    groups = [(p, t) for t in TIERS[1:] for p in POOLS]       # without a CPU tier no scheduler reaches 90% at 4x
    names = [p for p in POLICIES if p[0] != "EDF + oracle give-up"]
    w = 0.8 / len(names)
    for gi, ((kv, kv_name), (tier, tier_name)) in enumerate(groups):
        for pi, (name, label, color, _, _) in enumerate(names):
            ys = [data.get((kv, tier, name, 1.0, x)) for x in xs]
            if ys[0] is None or ys[0] < 90:
                val, txt = 0.0, f"<{xs[0]:.0f}"
            else:
                val, txt = xs[-1], f">={xs[-1]:.0f}"
                for a, b, ya, yb in zip(xs, xs[1:], ys, ys[1:]):
                    if yb < 90:
                        val = a + (b - a) * (ya - 90) / (ya - yb)
                        txt = f"{val:.1f}"
                        break
            x = gi + (pi - (len(names) - 1) / 2) * w
            ax.bar(x, val, w * 0.92, color=color, label=label if gi == 0 else None)
            ax.text(x, val + 0.15, txt, ha="center", va="bottom", fontsize=11, color=INK)
    ax.set_xticks(range(len(groups)))
    ax.set_xticklabels([f"{kv_name.split(' (')[0]}\n{tier_name}" for (kv, kv_name), (tier, tier_name) in groups], fontsize=12.5)
    ax.set_ylabel(f"sessions per hour at 90% on time (one {GPU})")
    ax.set_ylim(0, xs[-1] * 1.18)
    ax.grid(axis="y", color="#e5e5e5")
    ax.legend(frameon=False, fontsize=12, ncol=4, loc="upper left")
    fig.suptitle(title, x=0.06, y=0.975, ha="left", fontsize=19, fontweight="bold", color=INK)
    fig.text(0.06, 0.925, f"{ENG} with a CPU tier (3.2x), deadline = 4x each session's own time, smooth arrivals.\n"
             f"Measured at {xs[0]:.0f}-{xs[-1]:.0f} sessions per hour; '<{xs[0]:.0f}' means below 90% even at the lowest rate. "
             f"Without a CPU tier no scheduler reaches 90% at any measured rate.",
             ha="left", va="top", fontsize=12.5, color=MUT)
    fig.subplots_adjust(top=0.83, left=0.07, right=0.98, bottom=0.12)
    fig.savefig(out, facecolor="white")
    plt.close(fig)


def forecast_value(rows, out):
    """Gain over EDF (points of sessions on time) vs forecast error, one shared scale; give-up at P(finish) < 0.01."""
    data = pooled(rows, lambda r: (r["kv"], r["tier"], r["scheduler"]))
    sig = [(0.0, "EDF + oracle give-up"), (0.3, "EDF + give-up, error 0.3, p 0.01"), (0.6, "EDF + give-up, error 0.6, p 0.01"),
           (1.0, "EDF + give-up, error 1, p 0.01"), (1.6, "EDF + give-up, error 1.6, p 0.01")]
    colors = ["#2f6fdf", "#e4572e", "#29a35a", "#9b51e0"]
    fig, ax = plt.subplots(figsize=(16, 9), dpi=100)
    xs = [x for x, _ in sig]
    for n, ((kv, kv_name), (tier, tier_name)) in enumerate([(p, t) for p in POOLS for t in TIERS]):
        edf = data[(kv, tier, "EDF + LRU")]
        ys = [data[(kv, tier, name)] - edf for _, name in sig]
        real = data[(kv, tier, "EDF + give-up, forecast, p 0.01")] - edf
        label = f"{kv_name.split(' (')[0]}, {tier_name}  (EDF alone: {edf:.0f}% on time)"
        ax.plot(xs, ys, "-o", color=colors[n], lw=3, ms=8, label=label)
        ax.plot([1.70], [real], "D", color=colors[n], ms=13, mec=INK, mew=1.2)
    ax.axhline(0, color=INK, lw=1.5)
    ax.text(1.76, 1.6, "diamonds: Mallika's\nturn forecaster\n(sigma 1.7)", fontsize=12, color=INK, va="center")
    ax.set_xticks([0, 0.3, 0.6, 1.0, 1.6, 1.7])
    ax.set_xticklabels(["0\n(perfect)", "0.3", "0.6", "1.0", "1.6", ""])
    ax.set_xlim(-0.05, 2.1)
    ax.set_xlabel("forecast error (sigma): 0.3 = off by about x1.35, 1.0 = x2.7, 1.7 = x5.5")
    ax.set_ylabel("gain over EDF (points of sessions on time)")
    ax.grid(axis="y", color="#e5e5e5")
    ax.legend(frameon=False, fontsize=12.5, loc="lower left")
    fig.suptitle("A forecast helps only if it is far more accurate than today's", x=0.06, y=0.97, ha="left",
                 fontsize=20, fontweight="bold", color=INK)
    fig.text(0.06, 0.915, "EDF + give-up (a turn moves to the back when P(finish) < 1%) against plain EDF. FreeInference test "
             "week, validated L40S step engine, load 0.9, deadline 2x.", ha="left", fontsize=12.5, color=MUT)
    fig.subplots_adjust(top=0.86, left=0.07, right=0.98, bottom=0.12)
    fig.savefig(out, facecolor="white")
    plt.close(fig)


def forecaster_accuracy(herfc: Path, out):
    names = [("turn", "Turn table\n(time left in the turn)"), ("session", "Session table\n(time left in the session)"),
             ("rollout", "Rollout: tool + duration\n+ session tables")]
    stats, pts = [], {}
    for key, label in names:
        err, b, n, sample = [], [0, 0, 0], 0, []
        for k, line in enumerate(open(herfc / f"{key}.jsonl")):
            r = json.loads(line)
            y, q = r["actual"], r["q"]
            if not y or y <= 0 or q["0.5"] <= 0 or q["0.1"] <= 0:
                continue
            n += 1
            err.append(math.log(q["0.5"] / y))
            b[0] += y < q["0.1"]; b[1] += y < q["0.5"]; b[2] += y < q["0.9"]
            if k % 25 == 0:
                sample.append((y, q["0.5"]))
        m = sum(err) / len(err)
        sd = math.sqrt(sum((e - m) ** 2 for e in err) / len(err))
        typ = math.exp(sorted(abs(e) for e in err)[len(err) // 2])
        stats.append((label, sd, typ, [100 * x / n for x in b]))
        pts[key] = sample
    fig = plt.figure(figsize=(16, 9), dpi=100)
    ax1 = fig.add_axes([0.05, 0.12, 0.34, 0.66])
    s = pts["turn"]
    ax1.scatter([a for a, _ in s], [p for _, p in s], s=4, alpha=0.25, color="#2f6fdf", edgecolors="none")
    lim = (1, 1e5)
    ax1.plot(lim, lim, color=INK, lw=1.5)
    ax1.plot(lim, [x * 3 for x in lim], color=MUT, lw=1, ls="--")
    ax1.plot(lim, [x / 3 for x in lim], color=MUT, lw=1, ls="--")
    ax1.set_xscale("log"); ax1.set_yscale("log"); ax1.set_xlim(lim); ax1.set_ylim(lim)
    ax1.set_xlabel("actual time left (s)"); ax1.set_ylabel("forecast, median (s)")
    ax1.set_title("Turn table: forecast vs actual\n(dashed: off by 3x)", loc="left")
    ax2 = fig.add_axes([0.47, 0.12, 0.22, 0.66])
    labels = [x[0] for x in stats]
    ax2.barh(range(3), [x[2] for x in stats], color=["#2f6fdf", "#e4572e", "#29a35a"])
    for k, x in enumerate(stats):
        ax2.text(x[2] + 0.05, k, f"x{x[2]:.1f}  (sigma {x[1]:.2f})", va="center", fontsize=12)
    ax2.set_yticks(range(3)); ax2.set_yticklabels(labels, fontsize=11.5)
    ax2.set_xlim(0, 5.2); ax2.set_xlabel("typical error: off by a factor of")
    ax2.set_title("Typical error", loc="left")
    ax2.axvline(1.35, color=INK, ls=":", lw=2)
    ax2.text(1.4, -0.55, "needed: about x1.35 (sigma 0.3)", color=INK, fontsize=11)
    ax2.set_ylim(2.55, -0.75)
    ax3 = fig.add_axes([0.77, 0.12, 0.21, 0.66])
    for k, x in enumerate(stats):
        ax3.plot([10, 50, 90], x[3], "-o", color=["#2f6fdf", "#e4572e", "#29a35a"][k], lw=2.5, ms=7)
    ax3.plot([10, 50, 90], [10, 50, 90], color=INK, lw=1.2, ls="--")
    ax3.set_xticks([10, 50, 90]); ax3.set_yticks([10, 50, 90])
    ax3.set_xlabel("forecast percentile"); ax3.set_ylabel("% of actuals below it")
    ax3.set_title("Calibration (dashed: ideal;\ncolours as in the middle panel)", loc="left")
    fig.suptitle("Track 1's forecasters are calibrated but off by about 3x", x=0.05, y=0.97, ha="left",
                 fontsize=20, fontweight="bold", color=INK)
    fig.text(0.05, 0.915, "Every admitted request of Aug 16 - Sep 1 (380,746), fitted on May 17 - Aug 15. "
             "Give-up only pays when forecasts are within about x1.35.", ha="left", fontsize=12.5, color=MUT)
    fig.savefig(out, facecolor="white")
    plt.close(fig)


def validation(out):
    runs = ["Recompute run", "CPU-tier run"]
    real, slot, step = [1952.3, 1848.4], [2491.9, 2360.5], [1899.2, 1788.7]
    fig, ax = plt.subplots(figsize=(16, 9), dpi=100)
    w, x = 0.26, range(2)
    for k, (vals, label, color) in enumerate(((real, "real vLLM (L40S)", INK), (slot, "old slot model", "#bbbbbb"),
                                              (step, "step engine (fitted)", "#2f6fdf"))):
        bars = ax.bar([i + (k - 1) * w for i in x], vals, w, color=color, label=label)
        for i, b in enumerate(bars):
            txt = f"{vals[i]:,.0f} s" if k == 0 else f"{vals[i]:,.0f} s\n({100 * (vals[i] / real[i] - 1):+.0f}%)"
            ax.text(b.get_x() + w / 2, b.get_height() + 25, txt, ha="center", va="bottom", fontsize=13)
    ax.set_xticks(list(x)); ax.set_xticklabels(runs, fontsize=14)
    ax.set_ylabel("mean session time (s)"); ax.set_ylim(0, 3000)
    ax.legend(frameon=False, fontsize=13, loc="upper right")
    fig.suptitle("The simulator now matches real vLLM within 3%", x=0.06, y=0.97, ha="left", fontsize=20,
                 fontweight="bold", color=INK)
    fig.text(0.06, 0.915, "Two pressure runs on an L40S (Qwen2.5-7B, 3,936 requests each), replayed exactly. The step "
             "engine was fitted on separate microbenchmarks only. Per-session correlation 1.00.", ha="left", fontsize=12.5, color=MUT)
    fig.subplots_adjust(top=0.84, left=0.07, right=0.98)
    fig.savefig(out, facecolor="white")
    plt.close(fig)


def rows_of(src: Path, tr: str, kind: str) -> list[dict]:
    """A sweep's rows with the later additions merged in: LLF and LAS (x_*), and Continuum rerun in the recompute cells
    after its restore-cost fix (c_*), which replaces the earlier Continuum rows there."""
    rows = [json.loads(l) for l in open(src / f"{tr}_{kind}.jsonl")]
    fixed = src / f"c_{tr}_{kind}.jsonl"
    if fixed.exists() and not __import__("os").environ.get("SKIP_CONTINUUM_FIX"):
        rows = [r for r in rows if not (r["scheduler"] == "Continuum (TTL pins)" and r["tier"] == "recompute")]
        rows += [json.loads(l) for l in open(fixed)]
    extra = src / f"x_{tr}_{kind}.jsonl"
    if extra.exists():
        rows += [json.loads(l) for l in open(extra)]
    return rows


def main():
    global POOLS, GPU, ENG
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    h200 = "--h200" in sys.argv
    out = Path(args[0] if args else "data/slides/fig")
    out.mkdir(parents=True, exist_ok=True)
    style()
    src, pre = Path("data/slides"), ""
    if h200:                                               # the H200 set: 1M and 2M pools, its own sessions per hour
        src, pre = Path("data/slides/h200"), "h200_"
        POOLS = [(1000000.0, "1M-token pool"), (2000000.0, "2M-token pool (H200 holds 2.06M)")]
        GPU, ENG = "H200", "H200 step engine (fitted; no real-H200 end-to-end check)"
    rates = json.load(open(src / "rates.json"))           # load -> new sessions per hour on one GPU
    for tr in ("fi", "co"):
        xmap = {float(k.split(":")[1]): v for k, v in rates.items() if k.startswith(tr + ":")}
        for suffix, dl in (("", 2), ("4", 4)):
            if not (src / f"{tr}_load{suffix}.jsonl").exists():
                continue
            rows = rows_of(src, tr, f"load{suffix}")
            grid(rows, "load", f"new agent sessions per hour (one {GPU})",
                 f"{TRACE[tr]}: % of sessions on time as traffic grows",
                 f"{ENG}, deadline = {dl}x each session's own time. Solid: smooth arrivals; dashed: bursty.",
                 out / f"{pre}{tr}_rate_deadline{dl}x.png", xmap=xmap,
                 xticks=[(v, f"{v:.0f}") for v in sorted(xmap.values())])
            if suffix == "4":
                goodput(rows, xmap, f"{TRACE[tr]}: sessions per hour each scheduler can serve with 90% on time",
                        out / f"{pre}{tr}_goodput.png")
        rows = rows_of(src, tr, "scale")
        grid(rows, "scale", "deadline (x the session's own time)",
             f"{TRACE[tr]}: % of sessions on time as deadlines loosen",
             f"{ENG}, {xmap[0.9]:.0f} new sessions per hour. Solid: smooth arrivals; dashed: bursty.",
             out / f"{pre}{tr}_deadline.png", logx=True, xticks=[(v, f"{v:g}x") for v in sorted({r["scale"] for r in rows})])
    if h200:
        print("\n".join(sorted(str(p) for p in out.glob("h200_*.png"))))
        return
    forecast_value([json.loads(l) for l in open(src / "fi_forecast.jsonl")], out / "forecast_value.png")
    forecaster_accuracy(Path("data/herfc"), out / "forecaster_accuracy.png")
    validation(out / "validation.png")
    print("\n".join(sorted(str(p) for p in out.glob("*.png"))))


if __name__ == "__main__":
    main()
