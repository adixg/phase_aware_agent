"""Figures that characterise the FreeInference agentic trace itself: load over time, tools, sessions, tokens, time.

    python -m analysis.presentation.trace_figures

Reads the agent DAG (data/freeinference/dag_all/<day>.jsonl, one record per user turn; build it with
`python -m analysis.dag.build --week all --out data/freeinference/dag_all`, see analysis/dag/README.md). That covers
May 17 - Sep 1; the held-out days Sep 2-5 are not in it and are not read. One streaming pass, about a minute.

Writes data/freeinference/presentation/trace/*.png (200 dpi), the numbers behind each as tables/*.csv, and a README.md
that says what each figure shows. Nothing is tracked in git.

Conventions: a request is one LLM call. Load figures count subagent requests too (they reach the server); the session
figures count the parent chain only. Tool categories marked * in the trace (inferred from a shell command) are shown
without the mark. Clock times are UTC.
"""

from __future__ import annotations

import csv
import datetime as dt
import glob
import os
from collections import Counter, defaultdict

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import orjson  # noqa: E402

DAG = "data/freeinference/dag_all"
OUT = "data/freeinference/presentation/trace"
DPI = 200
TOP_HARNESSES = 7                          # the rest is "other"

SURFACE, INK, INK2, MUTED, GRID = "#fcfcfb", "#0b0b0b", "#52514e", "#8a8984", "#e4e3df"
SERIES = ("#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#6250d6", "#e34948")  # validated order
OTHER = "#b9b8b2"
BLUE_RAMP = ("#f4f8fd", "#cde2fb", "#9ec5f4", "#6da7ec", "#3987e5", "#256abf", "#184f95", "#0d366b")

plt.rcParams.update({
    "figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "savefig.facecolor": SURFACE, "font.size": 11,
    "text.color": INK, "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2, "axes.edgecolor": GRID,
    "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8,
    "axes.axisbelow": True, "axes.titlesize": 13, "axes.titleweight": "bold", "axes.titlelocation": "left",
    "legend.frameon": False, "lines.linewidth": 2, "lines.markersize": 7})

DESCRIPTIONS = {}


# ---------------------------------------------------------------- one pass over the trace

def cat(x: str) -> str:
    return x.lstrip("*")


class Trace:
    def __init__(self):
        self.days = []
        self.req_day_harness = defaultdict(Counter)        # day -> harness -> requests (with subagents)
        self.sess_day = defaultdict(set)
        self.user_day = defaultdict(set)
        self.starts, self.ends = [], []                    # every request, subagents included (ms)
        self.tool_calls = Counter()                        # category -> tool calls
        self.harness_tools = defaultdict(Counter)          # harness -> category -> tool calls
        self.round_by_cat = defaultdict(list)              # first category of a round -> round time (s)
        self.round_all = []
        self.width = Counter()
        self.outcomes = Counter()
        self.prompt, self.completion, self.cache_frac = [], [], []
        self.prompt_by_step = defaultdict(list)
        self.req_per_turn = []
        self.sess = defaultdict(lambda: {"turns": 0, "reqs": 0, "model_s": 0.0, "tool_s": 0.0, "pause_s": 0.0,
                                          "harness": None, "start": None, "end": None})
        self.model_requests = Counter()
        self.trigger = Counter()
        self.subagent_requests = 0

    def add_rounds(self, rounds, day, harness, sid, top: bool):
        for k, r in enumerate(rounds):
            self.req_day_harness[day][harness] += 1
            self.starts.append(r["start"])
            self.ends.append(r["end"])
            if not top:
                self.subagent_requests += 1
            for s in r["subs"]:
                self.add_rounds(s["rounds"], day, harness, sid, top=False)
            if not top:
                continue
            self.model_requests[r["model"]] += 1
            self.trigger[r["trigger"]] += 1
            if r["prompt"]:
                self.prompt.append(r["prompt"])
                self.cache_frac.append(min((r["cached"] or 0) / r["prompt"], 1.0))
                self.prompt_by_step[min(k, 200)].append(r["prompt"])
            if r["completion"] is not None:
                self.completion.append(r["completion"])
            for x in r["tools"]:
                c = cat(x["cat"])
                self.tool_calls[c] += 1
                self.harness_tools[harness][c] += 1
                self.outcomes[x["outcome"]] += 1
            if r["tools"]:
                self.width[min(len(r["tools"]), 8)] += 1
            if r["round_ms"] is not None and r["round_ms"] >= 0 and r["tools"]:
                s = r["round_ms"] / 1000
                self.round_by_cat[cat(r["tools"][0]["cat"])].append(s)
                self.round_all.append(s)

    def add(self, t: dict):
        day, harness, sid = t["day"], t["harness"], t["session"]
        self.sess_day[day].add(sid)
        self.user_day[day].add(t["user"])
        self.add_rounds(t["rounds"], day, harness, sid, top=True)
        self.req_per_turn.append(len(t["rounds"]))
        s = self.sess[sid]
        s["turns"] += 1
        s["reqs"] += len(t["rounds"])
        s["harness"] = harness
        s["model_s"] += sum(r["end"] - r["start"] for r in t["rounds"]) / 1000
        s["tool_s"] += sum(r["round_ms"] for r in t["rounds"] if r["round_ms"] and r["round_ms"] > 0) / 1000
        if t["idle_before_ms"]:
            s["pause_s"] += t["idle_before_ms"] / 1000
        s["start"] = t["start"] if s["start"] is None else min(s["start"], t["start"])
        s["end"] = t["end"] if s["end"] is None else max(s["end"], t["end"])


def load() -> Trace:
    tr = Trace()
    files = sorted(glob.glob(os.path.join(DAG, "2026-*.jsonl")))
    assert files, f"no DAG files in {DAG}: build them first (see the docstring)"
    for f in files:
        day = os.path.basename(f)[:10]
        assert day < "2026-09-02", f"{f} is a held-out day"
        tr.days.append(day)
        with open(f, "rb") as fh:
            for line in fh:
                tr.add(orjson.loads(line))
    tr.starts, tr.ends = np.array(tr.starts, dtype=np.int64), np.array(tr.ends, dtype=np.int64)
    return tr


# ---------------------------------------------------------------- helpers

def save(fig, name: str, description: str) -> None:
    os.makedirs(OUT, exist_ok=True)
    fig.savefig(os.path.join(OUT, f"{name}.png"), dpi=DPI, bbox_inches="tight")
    plt.close(fig)
    DESCRIPTIONS[name] = description
    print(f"  {name}.png")


def table(name: str, header: list, rows: list) -> None:
    os.makedirs(os.path.join(OUT, "tables"), exist_ok=True)
    with open(os.path.join(OUT, "tables", f"{name}.csv"), "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(header)
        w.writerows(rows)


def footer(fig, text: str, y: float = -0.02) -> None:
    fig.text(0.01, y, text, fontsize=9, color=MUTED, ha="left", va="top")



def date(day: str) -> dt.date:
    return dt.date.fromisoformat(day)


def harness_order(tr: Trace) -> list[str]:
    total = Counter()
    for c in tr.req_day_harness.values():
        total.update(c)
    return [h for h, _ in total.most_common(TOP_HARNESSES)]


def log_bins(lo: float, hi: float, n: int = 50) -> np.ndarray:
    return np.logspace(np.log10(lo), np.log10(hi), n)


def fmt_int(v: float) -> str:
    return f"{v / 1e6:.2f}M" if v >= 1e6 else f"{v / 1e3:.0f}K" if v >= 1e4 else f"{v:,.0f}"


# ---------------------------------------------------------------- figures

def requests_over_time(tr: Trace) -> None:
    top = harness_order(tr)
    days = tr.days
    x = [date(d) for d in days]
    layers = [[tr.req_day_harness[d][h] for d in days] for h in top]
    layers.append([sum(v for h, v in tr.req_day_harness[d].items() if h not in top) for d in days])
    fig, (ax, bx) = plt.subplots(2, 1, figsize=(12, 7.2), sharex=True, gridspec_kw={"height_ratios": [2.2, 1], "hspace": 0.12})
    colors = list(SERIES[:len(top)]) + [OTHER]
    ax.stackplot(x, layers, colors=colors, labels=top + ["other"], linewidth=0.6, edgecolor=SURFACE)
    total = np.sum(layers, axis=0)
    ax.set_ylabel("requests per day")
    ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: fmt_int(v)))
    ax.set_title("LLM requests per day, by harness")
    ax.legend(loc="upper left", ncol=4, fontsize=10)
    ax.margins(x=0)
    sessions = [len(tr.sess_day[d]) for d in days]
    users = [len(tr.user_day[d]) for d in days]
    bx.plot(x, sessions, color=INK2, label="sessions active")
    bx.plot(x, users, color=SERIES[0], label="distinct users")
    bx.set_ylabel("per day")
    bx.legend(loc="upper left", ncol=2, fontsize=10)
    bx.margins(x=0)
    for a in (ax, bx):
        for lo, hi, lab in (("2026-08-09", "2026-08-16", "tune"), ("2026-08-16", "2026-08-23", "validation")):
            a.axvspan(date(lo), date(hi), color=GRID, alpha=0.45, lw=0, zorder=0)
        a.set_ylim(bottom=0)
    ax.text(date("2026-08-12"), ax.get_ylim()[1] * 0.97, "tune", ha="center", va="top", fontsize=9, color=MUTED)
    ax.text(date("2026-08-19"), ax.get_ylim()[1] * 0.97, "valid.", ha="center", va="top", fontsize=9, color=MUTED)
    peak, low = int(np.argmax(total)), [d for d, v in zip(days, total) if d > "2026-07-01" and v < 1000]
    footer(fig, f"May 17 - Sep 1 (Sep 2-5 held out, not shown). {int(total.sum()):,} requests including "
                f"{tr.subagent_requests:,} from subagents; {len(tr.sess):,} sessions. Busiest day {days[peak]}: "
                f"{int(total[peak]):,} requests" + (f"; near-empty: {', '.join(low)} (as recorded)" if low else "") +
                ".\nShaded: the predictors' tuning and validation weeks. Spikes in June-July are eval:swe-bench batch runs.")
    table("01_requests_per_day", ["day", *top, "other", "total", "sessions", "users"],
          [[d, *[l[i] for l in layers], int(total[i]), sessions[i], users[i]] for i, d in enumerate(days)])
    save(fig, "01_requests_over_time", "Requests per day stacked by harness (top 7 + other), with sessions active and "
                                       "distinct users per day underneath.")


def requests_per_hour(tr: Trace) -> None:
    """Requests per hour over the whole trace: figure 01 at hourly resolution, one series."""
    t0 = int(dt.datetime.combine(date(tr.days[0]), dt.time(), dt.timezone.utc).timestamp() * 1000)
    t1 = int(dt.datetime.combine(date(tr.days[-1]) + dt.timedelta(days=1), dt.time(), dt.timezone.utc).timestamp() * 1000)
    bins = np.arange(t0, t1 + 1, 3_600_000)
    counts = np.histogram(tr.starts, bins)[0]
    x = [dt.datetime.fromtimestamp(b / 1000, dt.timezone.utc) for b in bins[:-1]]
    fig, ax = plt.subplots(figsize=(12, 4.8))
    ax.fill_between(x, counts, step="post", color=SERIES[0], alpha=0.25, lw=0)
    ax.step(x, counts, where="post", color=SERIES[0], lw=0.7)
    ax.set_ylabel("requests per hour")
    ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: fmt_int(v)))
    ax.set_title("LLM requests per hour")
    ax.margins(x=0)
    ax.set_ylim(bottom=0)
    for lo, hi in (("2026-08-09", "2026-08-16"), ("2026-08-16", "2026-08-23")):
        ax.axvspan(date(lo), date(hi), color=GRID, alpha=0.45, lw=0, zorder=0)
    ax.text(date("2026-08-12"), ax.get_ylim()[1] * 0.97, "tune", ha="center", va="top", fontsize=9, color=MUTED)
    ax.text(date("2026-08-19"), ax.get_ylim()[1] * 0.97, "valid.", ha="center", va="top", fontsize=9, color=MUTED)
    peak = int(np.argmax(counts))
    active = counts[counts > 0]
    footer(fig, f"May 17 - Sep 1 (Sep 2-5 held out, not shown), UTC hours, subagent requests included. Busiest hour "
                f"{x[peak]:%b %d %H:00}: {counts[peak]:,} requests; median {np.median(active):,.0f} over hours with any request,\n"
                f"{100 * (counts == 0).mean():.0f}% of hours empty (mostly early on). Shaded: the predictors' tuning and validation weeks.")
    table("11_requests_per_hour", ["hour_start_utc", "requests"], [[h.isoformat(), int(c)] for h, c in zip(x, counts)])
    save(fig, "11_requests_per_hour", "Requests per hour over the whole trace (figure 01 at hourly resolution, all harnesses together).")


def hour_weekday(tr: Trace) -> None:
    t = tr.starts // 1000
    hours = (t // 3600) % 24
    weekday = (t // 86400 + 3) % 7                         # 1970-01-01 was a Thursday: 0 = Monday
    grid = np.zeros((7, 24))
    np.add.at(grid, (weekday, hours), 1)
    n_weeks = len(tr.days) / 7
    grid /= n_weeks
    fig, ax = plt.subplots(figsize=(12, 3.9))
    from matplotlib.colors import LinearSegmentedColormap
    cmap = LinearSegmentedColormap.from_list("blue", BLUE_RAMP)
    im = ax.imshow(grid, aspect="auto", cmap=cmap, interpolation="nearest")
    ax.set_yticks(range(7), ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"])
    ax.set_xticks(range(0, 24, 2), [f"{h:02d}" for h in range(0, 24, 2)])
    ax.set_xlabel("hour of day (UTC)")
    ax.grid(False)
    for s in ax.spines.values():
        s.set_visible(False)
    cb = fig.colorbar(im, ax=ax, fraction=0.025, pad=0.01)
    cb.set_label("requests per hour (mean)")
    cb.outline.set_visible(False)
    ax.set_title("When requests arrive: mean requests per hour, by weekday and hour")
    hi, lo = np.unravel_index(grid.argmax(), grid.shape), np.unravel_index(grid.argmin(), grid.shape)
    footer(fig, f"Averaged over {n_weeks:.0f} weeks, subagent requests included. Busiest hour {grid.max():,.0f} requests, "
                f"quietest {grid.min():,.0f}: a peak-to-trough ratio of {grid.max() / max(grid.min(), 1):.1f}.")
    table("02_hour_weekday", ["weekday", *[f"h{h:02d}" for h in range(24)]],
          [[d, *np.round(grid[i], 1)] for i, d in enumerate(["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"])])
    save(fig, "02_hour_weekday", "Mean requests per hour for each weekday and hour of day (UTC): the daily and weekly cycle.")


def one_week(tr: Trace) -> None:
    """Arrivals per 10 minutes and requests in flight, over the busiest calendar week."""
    days = tr.days
    weekly = Counter()
    for d in days:
        weekly[date(d) - dt.timedelta(days=date(d).weekday())] += sum(tr.req_day_harness[d].values())
    monday = max((w for w in weekly if all((w + dt.timedelta(days=i)).isoformat() in days for i in range(7))), key=weekly.get)
    t0 = int(dt.datetime.combine(monday, dt.time(), dt.timezone.utc).timestamp() * 1000)
    t1 = t0 + 7 * 86400 * 1000
    m = (tr.starts >= t0) & (tr.starts < t1)
    bins = np.arange(t0, t1 + 1, 600_000)
    arrivals = np.histogram(tr.starts[m], bins)[0]
    grid = np.arange(t0, t1, 10_000)                                  # sampled every 10 s, summarised per 10 min
    s, e = np.sort(tr.starts), np.sort(tr.ends)
    inflight = np.searchsorted(s, grid, side="right") - np.searchsorted(e, grid, side="right")
    per_bin = inflight.reshape(-1, 60)
    fig, (ax, bx) = plt.subplots(2, 1, figsize=(12, 6), sharex=True, gridspec_kw={"hspace": 0.15})
    xa = [dt.datetime.fromtimestamp(b / 1000, dt.timezone.utc) for b in bins[:-1]]
    ax.fill_between(xa, arrivals, step="post", color=SERIES[0], alpha=0.25, lw=0)
    ax.step(xa, arrivals, where="post", color=SERIES[0], lw=1)
    ax.set_ylabel("requests per 10 min")
    ax.set_title(f"One week of load, {monday:%b %d} - {monday + dt.timedelta(days=6):%b %d}: arrivals and requests in flight")
    bx.fill_between(xa, per_bin.max(axis=1), step="post", color=GRID, lw=0, label="max in the 10 min")
    bx.step(xa, per_bin.mean(axis=1), where="post", color=INK2, lw=1, label="mean")
    bx.legend(loc="upper left", ncol=2, fontsize=10)
    bx.set_ylabel("requests in flight")
    import matplotlib.dates as mdates
    bx.xaxis.set_major_locator(mdates.DayLocator())
    bx.xaxis.set_major_formatter(mdates.DateFormatter("%a %d"))
    for a in (ax, bx):
        a.margins(x=0)
        a.set_ylim(bottom=0)
    footer(fig, f"Busiest complete week of the trace, subagent requests included. In flight: requests started and not yet "
                f"finished, sampled every 10 s (mean {inflight.mean():.1f}, max {inflight.max()}).\nArrivals per 10 min: "
                f"median {np.median(arrivals):.0f}, max {arrivals.max()}. The provider serves few requests at once; "
                f"what varies is how bursty they arrive.")
    table("03_one_week", ["bin_start_utc", "arrivals_10min"], [[x.isoformat(), int(a)] for x, a in zip(xa, arrivals)])
    save(fig, "03_one_week", "Arrivals per 10 minutes and requests in flight (mean and max per 10 minutes) over the "
                             "busiest complete week.")


def tool_mix(tr: Trace) -> None:
    total = sum(tr.tool_calls.values())
    items = tr.tool_calls.most_common()
    fig, ax = plt.subplots(figsize=(9, 6.2))
    names = [c for c, _ in items][::-1]
    shares = [100 * v / total for _, v in items][::-1]
    ax.barh(names, shares, color=SERIES[0], height=0.62)
    for i, v in enumerate(shares):
        ax.text(v + 0.3, i, f"{v:.1f}%", va="center", fontsize=9.5, color=INK2)
    ax.set_xlabel("share of tool calls (%)")
    ax.grid(axis="y", visible=False)
    ax.set_xlim(0, max(shares) * 1.15)
    ax.set_title("Which tools agents call")
    w = sum(tr.width.values())
    multi = 100 * sum(v for k, v in tr.width.items() if k > 1) / w
    err = 100 * sum(v for k, v in tr.outcomes.items() if k != "ok") / max(sum(tr.outcomes.values()), 1)
    footer(fig, f"{total:,} tool calls in 16 categories (the trace's own; shell commands are categorised by what they do). "
                f"{multi:.0f}% of tool rounds call more than one tool at once; {err:.1f}% of calls do not end 'ok'.")
    table("04_tool_mix", ["category", "calls", "share"], [[c, v, round(v / total, 4)] for c, v in items])
    table("04_tool_width", ["tools_in_round (8 = 8+)", "rounds"], sorted(tr.width.items()))
    table("04_tool_outcomes", ["outcome", "calls"], tr.outcomes.most_common())
    save(fig, "04_tool_mix", "Share of all tool calls by tool category, with the share of multi-tool rounds and of failed calls.")


def tool_by_harness(tr: Trace) -> None:
    top = harness_order(tr)
    cats = [c for c, _ in tr.tool_calls.most_common()]
    m = np.array([[tr.harness_tools[h][c] for c in cats] for h in top], dtype=float)
    m = 100 * m / m.sum(axis=1, keepdims=True)
    from matplotlib.colors import LinearSegmentedColormap
    cmap = LinearSegmentedColormap.from_list("blue", BLUE_RAMP)
    fig, ax = plt.subplots(figsize=(12, 4.4))
    im = ax.imshow(m, aspect="auto", cmap=cmap, vmin=0, vmax=max(40, m.max()))
    ax.set_xticks(range(len(cats)), cats, rotation=40, ha="right")
    ax.set_yticks(range(len(top)), top)
    ax.grid(False)
    for s in ax.spines.values():
        s.set_visible(False)
    for i in range(len(top)):
        for j in range(len(cats)):
            if m[i, j] >= 1:
                ax.text(j, i, f"{m[i, j]:.0f}", ha="center", va="center", fontsize=8.5,
                        color=SURFACE if m[i, j] > 22 else INK)
    cb = fig.colorbar(im, ax=ax, fraction=0.02, pad=0.01)
    cb.set_label("% of the harness's tool calls")
    cb.outline.set_visible(False)
    ax.set_title("Tool mix differs by harness: each row's share of its tool calls")
    footer(fig, "The seven harnesses with the most requests; cells under 1% unlabeled. "
                "Why harness is one of the strongest inputs to the predictors.", y=-0.2)
    table("05_tool_by_harness", ["harness", *cats], [[h, *np.round(m[i], 2)] for i, h in enumerate(top)])
    save(fig, "05_tool_by_harness", "Each harness's tool calls split by category (row percentages).")


def round_times(tr: Trace) -> None:
    cats = [c for c, _ in tr.tool_calls.most_common() if len(tr.round_by_cat.get(c, [])) >= 200]
    q = {c: np.percentile(tr.round_by_cat[c], [10, 50, 90, 99]) for c in cats}
    cats.sort(key=lambda c: q[c][1])
    fig, (ax, bx) = plt.subplots(1, 2, figsize=(13, 6), gridspec_kw={"width_ratios": [1.35, 1], "wspace": 0.28})
    for i, c in enumerate(cats):
        p10, p50, p90, p99 = q[c]
        ax.plot([p10, p90], [i, i], color=SERIES[0], lw=4, solid_capstyle="round", alpha=0.45)
        ax.plot([p90, p99], [i, i], color=SERIES[0], lw=1.2, alpha=0.6)
        ax.plot(p50, i, "o", color=SERIES[0], mec=SURFACE, mew=1.5)
    ax.set_yticks(range(len(cats)), cats)
    ax.set_xscale("log")
    ax.set_xlabel("round time, seconds (log)")
    ax.grid(axis="y", visible=False)
    ax.set_title("Tool round time by tool")
    ax.text(0.99, 0.02, "dot median · bar p10-p90 · line to p99", transform=ax.transAxes, ha="right", fontsize=9, color=MUTED)
    x = np.sort(np.array(tr.round_all))
    x = x[x > 0]
    ccdf = 1 - np.arange(len(x)) / len(x)
    idx = np.unique(np.geomspace(1, len(x), 600).astype(int) - 1)
    bx.plot(x[idx], ccdf[idx], color=INK2)
    bx.set_xscale("log")
    bx.set_yscale("log")
    bx.set_xlabel("round time, seconds (log)")
    bx.set_ylabel("share of rounds longer (log)")
    bx.set_title("Heavy tail: all rounds")
    for v, lab in ((60, "1 min"), (3600, "1 h")):
        bx.axvline(v, color=GRID, lw=1, zorder=0)
        bx.text(v * 1.1, 0.5, lab, fontsize=9, color=MUTED)
    over = 100 * (x > 3600).mean()
    share = 100 * x[x > 3600].sum() / x.sum()
    footer(fig, f"{len(x):,} tool rounds (from the response ending to the next request starting); a round's tools share one time. "
                f"Median {np.median(x):.1f} s, mean {x.mean():.1f} s, p99 {np.percentile(x, 99):.0f} s; "
                f"{over:.2f}% last over an hour and hold {share:.0f}% of all round time.")
    table("06_round_times", ["category", "rounds", "p10_s", "p50_s", "p90_s", "p99_s"],
          [[c, len(tr.round_by_cat[c]), *np.round(q[c], 3)] for c in cats])
    save(fig, "06_round_times", "Tool round time per tool category (median, p10-p90, p99, log scale) and the "
                                "distribution of all round times (share longer than x, log-log).")


def round_time_box(tr: Trace) -> None:
    """Figure 12's data as horizontal box plots: one row per tool, ordered by median, on one log axis."""
    cats = sorted((c for c in tr.round_by_cat if len(tr.round_by_cat[c]) >= 200), key=lambda c: np.median(tr.round_by_cat[c]))
    data = [np.maximum(np.array(tr.round_by_cat[c]), 0.01) for c in cats]   # a 0 s round sits at 10 ms on the log axis
    fig, ax = plt.subplots(figsize=(11, 0.36 * len(cats) + 1.6))
    for i, v in enumerate(data, 1):                    # flat: thin line 5-95%, thick line 25-75%, dot at the median
        p5, p25, p50, p75, p95 = np.percentile(v, [5, 25, 50, 75, 95])
        ax.plot([p5, p95], [i, i], color=SERIES[0], lw=1.3, alpha=0.7, solid_capstyle="butt")
        ax.plot([p25, p75], [i, i], color=SERIES[0], lw=6, solid_capstyle="round")
        ax.plot(p50, i, "o", color=SURFACE, mec=INK, mew=1.6, ms=7, zorder=3)
    ax.set_ylim(0.4, len(cats) + 0.6)
    ax.set_yticks(range(1, len(cats) + 1), cats)
    ax.set_xscale("log")
    ticks = [0.1, 1, 10, 60, 600, 3600]
    ax.set_xticks(ticks, ["0.1 s", "1 s", "10 s", "1 min", "10 min", "1 h"])
    ax.set_xlim(0.05, 3600 * 3)
    ax.grid(axis="y", visible=False)
    out = []
    for i, (c, v) in enumerate(zip(cats, data), 1):
        p = np.percentile(v, [5, 25, 50, 75, 95])
        ax.text(3600 * 2.6, i, f"{p[2]:.1f} s   n={len(v):,}", va="center", ha="right", fontsize=9, color=INK2)
        out.append([c, len(v), *np.round(p, 3)])
    ax.set_xlabel("round time (log scale)")
    ax.set_title("Tool round time by tool")
    footer(fig, "Ordered by median (printed at right with the number of rounds); rounds beyond 5-95% not drawn. A round is labelled "
                "by its first tool, and all tools of a round\nshare one time (6% of rounds call several). Same data as figure 12; "
                "the longest rounds (up to days) lie past the 95% line.", y=-0.02)
    table("13_round_time_box", ["category", "rounds", "p5_s", "p25_s", "p50_s", "p75_s", "p95_s"], out)
    save(fig, "13_round_time_box", "Round time per tool category, ordered by median.")


def round_time_by_tool(tr: Trace) -> None:
    """The full distribution of round time for each tool category: small multiples on one log axis."""
    cats = sorted((c for c in tr.round_by_cat if len(tr.round_by_cat[c]) >= 200), key=lambda c: np.median(tr.round_by_cat[c]))
    lo, hi = 0.1, 3600.0
    bins = log_bins(lo, hi, 41)
    cols = 4
    rows = -(-len(cats) // cols)
    fig, axes = plt.subplots(rows, cols, figsize=(14, 2.3 * rows + 0.6), sharex=True, sharey=True,
                             gridspec_kw={"hspace": 0.55, "wspace": 0.12})
    axes = np.atleast_2d(axes)
    out = []
    for i, ax in enumerate(axes.flat):
        if i >= len(cats):
            ax.set_visible(False)
            continue
        c = cats[i]
        v = np.clip(np.array(tr.round_by_cat[c]), lo, hi * 0.999)  # beyond the axis: counted in the end bins
        share = 100 * np.histogram(v, bins)[0] / len(v)
        ax.stairs(share, bins, fill=True, color=SERIES[0], alpha=0.35)
        ax.stairs(share, bins, color=SERIES[0], lw=1.1)
        med = float(np.median(tr.round_by_cat[c]))
        ax.axvline(med, color=INK, lw=1.1, ls=(0, (3, 2)))
        ax.set_xscale("log")
        ax.set_title(c, fontsize=11.5)
        ax.text(0.98, 0.93, f"median {med:.1f} s\nn = {len(v):,}", transform=ax.transAxes, ha="right", va="top",
                fontsize=8.5, color=INK2)
        ax.set_xticks([0.1, 1, 10, 60, 600, 3600], ["0.1", "1", "10", "1m", "10m", "1h"])
        out.append([c, len(v), *np.round(share, 3)])
    for ax in axes[:, 0]:
        ax.set_ylabel("% of rounds")
    for ax in axes[-1]:
        ax.set_xlabel("round time (log)")
    fig.suptitle("Tool round time distribution, per tool (ordered by median)", x=0.125, ha="left", fontweight="bold", fontsize=13)
    footer(fig, "Each panel: the share of that tool's rounds in each time bin, same axes everywhere; dashed line the median. A round is "
                "labelled by its first tool,\nand all tools of a round share one time in this trace (6% of rounds call several). "
                "Times under 0.1 s or over 1 h are counted in the end bins.", y=0.0)
    table("12_round_time_by_tool", ["category", "rounds", *[f"bin_{b:.3g}s" for b in bins[:-1]]], out)
    save(fig, "12_round_time_by_tool", "Distribution of round time for each tool category (small multiples, shared log axis, "
                                       "share of the tool's rounds per bin, median marked).")


def session_shape(tr: Trace) -> None:
    turns = np.array([s["turns"] for s in tr.sess.values()])
    reqs = np.array(tr.req_per_turn)
    sys_s = np.array([s["model_s"] + s["tool_s"] for s in tr.sess.values()])
    fig, axes = plt.subplots(1, 3, figsize=(14, 4.4), gridspec_kw={"wspace": 0.3})
    for ax, v, lab, title, cap in ((axes[0], turns, "user turns per session", "Turns per session", 30),
                                   (axes[1], reqs, "requests per user turn", "Requests per turn", 40),
                                   (axes[2], sys_s, "system time per session, s (log)", "Session length (system time)", None)):
        v = v[v >= 1]
        med = np.median(v)
        if cap:                                           # whole numbers: one bar per value, the tail in a last bar
            counts = np.bincount(np.minimum(v, cap).astype(int), minlength=cap + 1)[1:]
            xs = np.arange(1, cap + 1)
            ax.bar(xs, counts, width=0.8, color=SERIES[0], alpha=0.85)
            ax.bar(cap, counts[-1], width=0.8, color=OTHER)
            ax.text(cap, counts[-1], f"{cap}+", ha="center", va="bottom", fontsize=9, color=INK2)
            ax.set_xlim(0.3, cap + 0.7)
            ax.grid(axis="x", visible=False)
        else:
            ax.hist(v, bins=log_bins(1, v.max() * 1.01, 40), color=SERIES[0], alpha=0.85, edgecolor=SURFACE, lw=0.6)
            ax.set_xscale("log")
        ax.set_xlabel(lab)
        ax.set_title(title)
        ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda x, _: fmt_int(x)))
        top = ax.get_ylim()[1]
        ax.set_ylim(top=top * 1.12)
        ax.axvline(med, color=INK, lw=1.2, ls=(0, (3, 2)))
        ax.text(med * (1.12 if not cap else 1) + (0.6 if cap else 0), top * 1.06,
                f"median {med:,.0f}" + ("" if cap else " s"), fontsize=9.5, color=INK, va="center")
    axes[0].set_ylabel("count")
    single = 100 * (turns == 1).mean()
    footer(fig, f"{len(turns):,} sessions, {len(reqs):,} user turns, parent chain only. {single:.0f}% of sessions have one turn; "
                f"mean {turns.mean():.1f} turns and {reqs.mean():.1f} requests per turn (p90 {np.percentile(reqs, 90):.0f}). "
                f"System time = model time + tool rounds, user pauses excluded.")
    table("07_session_shape", ["measure", "n", "p10", "p50", "p90", "p99", "mean"],
          [[n, len(v), *np.round(np.percentile(v, [10, 50, 90, 99]), 1), round(float(v.mean()), 1)]
           for n, v in (("turns_per_session", turns), ("requests_per_turn", reqs), ("system_s_per_session", sys_s))])
    save(fig, "07_session_shape", "User turns per session and requests per turn (one bar per value, the tail in the last "
                                  "bar), and each session's system time (log scale).")


def tokens(tr: Trace) -> None:
    p = np.array(tr.prompt)
    c = np.array(tr.completion)
    cf = np.array(tr.cache_frac)
    fig, axes = plt.subplots(1, 3, figsize=(14, 4.4), gridspec_kw={"wspace": 0.3})
    ax = axes[0]
    ax.hist(p[p > 0], bins=log_bins(100, p.max() * 1.01, 45), color=SERIES[0], alpha=0.85, edgecolor=SURFACE, lw=0.6,
            label="prompt")
    ax.hist(c[c > 0], bins=log_bins(1, c.max() * 1.01, 45), color=SERIES[1], alpha=0.75, edgecolor=SURFACE, lw=0.6,
            label="output")
    ax.set_xscale("log")
    ax.set_xlabel("tokens per request (log)")
    ax.set_ylabel("requests")
    ax.set_title("Prompt and output size")
    ax.legend(fontsize=10)
    for a in (ax, axes[2]):
        a.yaxis.set_major_formatter(plt.FuncFormatter(lambda x, _: fmt_int(x)))
    bx = axes[1]
    steps = [k for k in sorted(tr.prompt_by_step) if k <= 100 and len(tr.prompt_by_step[k]) >= 100]
    qs = np.array([np.percentile(tr.prompt_by_step[k], [25, 50, 75]) for k in steps])
    bx.fill_between(steps, qs[:, 0], qs[:, 2], color=SERIES[0], alpha=0.2, lw=0)
    bx.plot(steps, qs[:, 1], color=SERIES[0])
    bx.set_xlabel("step within the turn")
    bx.set_ylabel("prompt tokens")
    bx.yaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v / 1e3:.0f}K"))
    bx.set_title("Prompt size by step in the turn")
    bx.set_ylim(bottom=0)
    bx.text(0.98, 0.04, "median, band 25-75%", transform=bx.transAxes, ha="right", fontsize=9, color=MUTED)
    cx = axes[2]
    cx.hist(100 * cf, bins=np.linspace(0, 100, 41), color=SERIES[2], alpha=0.85, edgecolor=SURFACE, lw=0.6)
    cx.set_xlabel("share of the prompt served from cache (%)")
    cx.set_title("Prefix cache hits")
    total_cached = float(np.sum(cf * p)) / p.sum()
    footer(fig, f"{len(p):,} parent-chain requests. Prompt median {np.median(p):,.0f} tokens (p90 {np.percentile(p, 90):,.0f}); "
                f"output median {np.median(c):,.0f}, {np.median(p) / max(np.median(c), 1):.0f}x smaller. "
                f"{100 * total_cached:.0f}% of all prompt tokens were cached by the provider: most of each prompt repeats the last.\n"
                f"Prompts start a turn already large (the conversation so far is carried in) and grow slowly with each step.")
    table("08_tokens", ["measure", "p10", "p50", "p90", "p99", "mean"],
          [[n, *np.round(np.percentile(v, [10, 50, 90, 99]), 2), round(float(v.mean()), 2)]
           for n, v in (("prompt_tokens", p), ("output_tokens", c), ("cached_share", cf))])
    table("08_prompt_by_step", ["step", "p25", "p50", "p75", "requests"],
          [[k, *np.round(qs[i], 0), len(tr.prompt_by_step[k])] for i, k in enumerate(steps)])
    save(fig, "08_tokens", "Prompt and output tokens per request, prompt growth with the step in a turn, and the share "
                           "of each prompt served from the provider's cache.")


def time_split(tr: Trace) -> None:
    top = harness_order(tr)
    rows = []
    for h in ["all"] + top:
        ss = [s for s in tr.sess.values() if h == "all" or s["harness"] == h]
        tot = np.array([[s["model_s"], s["tool_s"], s["pause_s"]] for s in ss]).sum(axis=0)
        rows.append((h, len(ss), *(100 * tot / tot.sum())))
    fig, ax = plt.subplots(figsize=(11, 5))
    labels = [f"{h}  ({n:,})" for h, n, *_ in rows][::-1]
    parts = np.array([r[2:] for r in rows])[::-1]
    names = ("model (LLM requests)", "tool rounds", "user pauses between turns")
    colors = (SERIES[0], SERIES[1], OTHER)
    left = np.zeros(len(rows))
    for j in range(3):
        ax.barh(labels, parts[:, j], left=left, color=colors[j], label=names[j], height=0.62, edgecolor=SURFACE, lw=2)
        for i, v in enumerate(parts[:, j]):
            if v >= 6:
                ax.text(left[i] + v / 2, i, f"{v:.0f}%", ha="center", va="center", fontsize=9.5,
                        color=SURFACE if j < 2 else INK)
        left += parts[:, j]
    ax.set_xlim(0, 100)
    ax.set_xlabel("share of session wall time (%)")
    ax.grid(axis="y", visible=False)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.13), ncol=3, fontsize=10)
    ax.set_title("Where a session's time goes")
    footer(fig, "\n\nSummed over sessions (sessions per harness in brackets). Model time is each request's start to end on the "
                "provider; tool rounds run from a response ending to the next request; pauses are the gaps before user turns.")
    table("09_time_split", ["harness", "sessions", "model_pct", "tool_pct", "pause_pct"],
          [[h, n, *np.round(v, 2)] for h, n, *v in rows])
    save(fig, "09_time_split", "Share of summed session wall time spent in LLM requests, tool rounds, and user pauses, "
                               "overall and per harness.")


def mix(tr: Trace) -> None:
    harness_sessions = Counter(s["harness"] for s in tr.sess.values())
    models = tr.model_requests.most_common()
    top_models = models[:10]
    other = sum(v for _, v in models[10:])
    fig, (ax, bx) = plt.subplots(1, 2, figsize=(13, 5.2), gridspec_kw={"wspace": 0.45})
    hs = harness_sessions.most_common()
    hn, hv = [h for h, _ in hs][::-1], [v for _, v in hs][::-1]
    ax.barh(hn, hv, color=SERIES[0], height=0.62)
    for i, v in enumerate(hv):
        ax.text(v, i, f" {v:,}", va="center", fontsize=9.5, color=INK2)
    ax.set_xlabel("sessions")
    ax.set_title("Sessions by harness")
    ax.grid(axis="y", visible=False)
    ax.set_xlim(0, max(hv) * 1.18)
    mn = [m for m, _ in top_models] + (["other"] if other else [])
    mv = [v for _, v in top_models] + ([other] if other else [])
    tot = sum(mv)
    bx.barh(mn[::-1], [100 * v / tot for v in mv][::-1], color=SERIES[2], height=0.62)
    for i, v in enumerate([100 * v / tot for v in mv][::-1]):
        bx.text(v, i, f" {v:.1f}%", va="center", fontsize=9.5, color=INK2)
    bx.set_xlabel("share of requests (%)")
    bx.set_title("Requests by model")
    bx.grid(axis="y", visible=False)
    bx.set_xlim(0, max(100 * v / tot for v in mv) * 1.2)
    users = len({u for us in tr.user_day.values() for u in us})
    trig = 100 * tr.trigger["user"] / sum(tr.trigger.values())
    footer(fig, f"{len(tr.sess):,} sessions from {users:,} users in {len(harness_sessions)} harnesses, {len(models)} models. "
                f"{trig:.0f}% of requests follow a user message; the rest follow a tool result.")
    table("10_harness_sessions", ["harness", "sessions"], hs)
    table("10_model_requests", ["model", "requests"], models)
    save(fig, "10_mix", "Sessions per harness and share of requests per model.")


def readme(tr: Trace) -> None:
    lines = ["# Trace characterisation figures", "",
             "Made by `python -m analysis.presentation.trace_figures` from the agent DAG (`data/freeinference/dag_all`), "
             "May 17 - Sep 1, 2026; the held-out days Sep 2-5 are not read. The numbers behind each figure are in `tables/`.",
             "Load figures count subagent requests; session figures count the parent chain. Clock times are UTC.", "",
             "| File | Shows |", "|---|---|"]
    lines += [f"| `{k}.png` | {v} |" for k, v in DESCRIPTIONS.items()]
    with open(os.path.join(OUT, "README.md"), "w") as fh:
        fh.write("\n".join(lines) + "\n")


def main():
    print("reading the DAG ...", flush=True)
    tr = load()
    print(f"  {len(tr.days)} days, {len(tr.sess):,} sessions, {len(tr.starts):,} requests", flush=True)
    for f in (requests_over_time, hour_weekday, one_week, tool_mix, tool_by_harness, round_times, session_shape,
              tokens, time_split, mix, requests_per_hour, round_time_by_tool, round_time_box):
        f(tr)
    readme(tr)
    print(f"wrote {OUT}")


if __name__ == "__main__":
    main()
