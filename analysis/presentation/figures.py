"""Presentation figures and tables for the prediction work, built only from the per-row predicted-against-actual files.

    python -m analysis.presentation.figures

Reads (nothing else; no week is scored again):
  data/freeinference/predictions/validation/*.csv    predictors 1-3 and the combined forecast, Aug 16 - 22
  data/freeinference/compare/next_tool/*.csv         the four next-tool models, Aug 23 - Sep 1
  data/freeinference/compare/next_tool/gbt_next_tool_internals.json
and, only to attach each request's harness to the comparison files, the next-tool rows of Aug 23 - Sep 1 (features only).
Writes data/freeinference/presentation/figures/*.png and tables/*.csv (not tracked). See README.md for what each shows.
"""

from __future__ import annotations

import csv
import io
import json
import os
from collections import defaultdict

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

PRED = "data/freeinference/predictions/validation"
COMP = "data/freeinference/compare/next_tool"
OUT = "data/freeinference/presentation"
WEEK_GATES = "validation week Aug 16-22"
WEEK_COMP = "comparison validation Aug 23 - Sep 1"
BOOT, SEED, BAR, DPI = 1000, 0, 0.05, 200

# colours: one per entity, the same in every figure (validated categorical slots 1-3 and 7; baselines in neutral grey)
SURFACE, INK, INK2, MUTED, GRID = "#fcfcfb", "#0b0b0b", "#52514e", "#8a8984", "#e4e3df"
TREES, TABLE, SOFTMAX, COMBINED, BASE = "#2a78d6", "#eb6834", "#1baf7a", "#6250d6", "#8a8984"
LOGNORMAL = "#eda100"                            # validated categorical slot 4
DURATION_MODELS = (("gbt_duration", "Gradient-boosted trees", TREES), ("softmax_duration", "Softmax over time bins", SOFTMAX),
                   ("lognormal_duration", "Log-normal regression", LOGNORMAL))
NEXT_MODELS = (("gbt_next_tool", "Gradient-boosted trees", TREES), ("softmax_next_tool", "Softmax regression", SOFTMAX),
               ("table_next_tool", "Predictor 1 (table)", TABLE), ("prev_tool_table", "Baseline (previous tool)", BASE))
STEPS = {"next_tool": (3, 5, 10, 20), "tool_duration": (1, 2, 5, 10, 20), "time_left": (0, 1, 2, 5), "online": (0, 1, 2, 5, 10)}

plt.rcParams.update({
    "figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "savefig.facecolor": SURFACE, "font.size": 11,
    "text.color": INK, "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2, "axes.edgecolor": GRID,
    "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8,
    "axes.axisbelow": True, "axes.titlesize": 13, "axes.titleweight": "bold", "axes.titlelocation": "left",
    "legend.frameon": False, "lines.linewidth": 2, "lines.markersize": 7})


# ---------------------------------------------------------------- reading and statistics

def read(path) -> dict[str, np.ndarray]:
    """A CSV as columns: numeric where every non-empty value parses, else strings. Empty numeric cells are NaN."""
    with open(path) as fh:
        r = csv.reader(fh)
        head = next(r)
        cols = list(zip(*r))
    out = {}
    for name, vals in zip(head, cols):
        try:
            out[name] = np.array([float(v) if v != "" else np.nan for v in vals])
        except ValueError:
            out[name] = np.array(vals)
    return out


def reduction(a, b, steps, sessions, step_set, seed=SEED) -> tuple[float, float, float]:
    """Relative reduction of mean score a over b, averaged over the decision steps, with a 95% bootstrap over sessions."""
    ids = np.unique(sessions, return_inverse=True)[1]
    n = ids.max() + 1
    per = [(np.bincount(ids[m], a[m], n), np.bincount(ids[m], b[m], n), np.bincount(ids[m], minlength=n).astype(float))
           for m in (steps == t for t in step_set) if m.any()]
    point = float(np.mean([1 - sa.sum() / sb.sum() for sa, sb, _ in per]))
    rng = np.random.default_rng(seed)
    boot = [np.mean([1 - (w @ sa) / (w @ sb) for sa, sb, c in per if w @ c > 0])
            for w in (rng.multinomial(n, np.full(n, 1 / n)).astype(float) for _ in range(BOOT))]
    lo, hi = np.percentile(boot, [2.5, 97.5])
    return point, float(lo), float(hi)


def step_mean(x, steps, step_set) -> float:
    return float(np.mean([x[steps == t].mean() for t in step_set if (steps == t).any()]))


def pit(below, at, seed=SEED) -> np.ndarray:
    """Randomised probability integral transform: uniform on 0-1 when the forecasts are calibrated."""
    return below + np.random.default_rng(seed).random(len(below)) * (at - below)


def table(name, header, rows) -> None:
    os.makedirs(os.path.join(OUT, "tables"), exist_ok=True)
    with open(os.path.join(OUT, "tables", f"{name}.csv"), "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(header)
        w.writerows(rows)


def save(fig, name, source) -> None:
    """Render the figure cropped tight, then add the source line in a strip underneath (so it can never overlap or be cut)."""
    buf = io.BytesIO()
    fig.savefig(buf, dpi=DPI, bbox_inches="tight", pad_inches=0.2)
    plt.close(fig)
    img = plt.imread(io.BytesIO(buf.getvalue()))
    h, w = img.shape[:2]
    strip = 0.32 * DPI
    out = plt.figure(figsize=(w / DPI, (h + strip) / DPI), dpi=DPI)
    ax = out.add_axes((0, strip / (h + strip), 1, h / (h + strip)))
    ax.imshow(img, interpolation="none")
    ax.axis("off")
    out.text(0.2 / (w / DPI), 0.5 * strip / (h + strip), source, fontsize=8.5, color=MUTED, ha="left", va="center", wrap=True)
    os.makedirs(os.path.join(OUT, "figures"), exist_ok=True)
    out.savefig(os.path.join(OUT, "figures", f"{name}.png"), dpi=DPI)
    plt.close(out)
    print(f"  {name}.png")


def pct(x) -> str:
    return f"{100 * x:+.1f}%"


def label(c: str) -> str:
    return {"__none__": "turn ends", "turn_ends": "turn ends"}.get(c, c.lstrip("*"))


# ---------------------------------------------------------------- figures

def gates():
    """01: each predictor against its baseline on its validation week, with the 5% bar."""
    nt, du, tl, on = (read(os.path.join(PRED, f)) for f in ("next_tool.csv", "tool_duration.csv", "time_left.csv", "time_left_online.csv"))
    rows = [("Predictor 1: next tool", "Brier", reduction(nt["model_brier"], nt["base_brier"], nt["step"], nt["session"], STEPS["next_tool"])),
            ("Predictor 2: tool duration", "CRPS", reduction(du["model_crps_s"], du["base_crps_s"], du["step"], du["session"], STEPS["tool_duration"])),
            ("Predictor 3: time left", "CRPS", reduction(tl["rem_path_s_model_crps"], tl["rem_path_s_base_crps"], tl["turn"], tl["session"], STEPS["time_left"])),
            ("Combined online time left", "CRPS", reduction(on["comb_crps_s"], on["hist_crps_s"], on["step"], on["session"], STEPS["online"]))]
    table("01_gates", ["predictor", "score", "reduction_vs_baseline", "ci_low", "ci_high", "passes_5pct_bar"],
          [(n, s, round(p, 5), round(lo, 5), round(hi, 5), int(p >= BAR and lo > 0)) for n, s, (p, lo, hi) in rows])
    fig, ax = plt.subplots(figsize=(9, 4))
    for i, (n, s, (p, lo, hi)) in enumerate(rows[::-1]):
        ok = p >= BAR and lo > 0
        ax.plot([lo, hi], [i, i], color=TABLE if ok else MUTED, lw=2.5, solid_capstyle="round")
        ax.plot(p, i, "o", color=TABLE if ok else MUTED, ms=9, mec=SURFACE, mew=2)
        ax.text(max(hi, 0.12) + 0.004, i, f"{pct(p)}  ({pct(lo)} to {pct(hi)})  {'passes' if ok else 'fails'}",
                va="center", fontsize=10, color=INK if ok else INK2)
    ax.axvline(0, color=INK2, lw=1)
    ax.axvline(BAR, color=INK2, lw=1, ls=(0, (4, 3)))
    ax.set_ylim(-0.75, len(rows) - 0.5)
    ax.text(BAR, -0.7, " 5% bar", color=INK2, fontsize=9, va="bottom")
    ax.set_yticks(range(len(rows)), [f"{n}  ({s})" for n, s, _ in rows[::-1]])
    ax.set_xlim(-0.02, 0.25)
    ax.xaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1, decimals=0))
    ax.set_xlabel("Score reduction against the baseline (higher is better); a pass needs >= 5% and the interval above 0")
    ax.set_title("Pre-registered gates: two of four predictors pass")
    ax.grid(axis="y", visible=False)
    save(fig, "01_gates", f"{WEEK_GATES}; 95% intervals from 1,000 bootstrap draws over sessions. "
                          "Baselines: previous tool / tool category / turn index / history tables.")


def next_tool_files():
    files = {k: read(os.path.join(COMP, f"{k}.csv")) for k, _, _ in NEXT_MODELS}
    ref = files["gbt_next_tool"]
    for k, f in files.items():
        assert (f["session"] == ref["session"]).all() and (f["step"] == ref["step"]).all(), k
    return files


def harness_of(ref) -> np.ndarray:
    """Each comparison row's harness, from the next-tool rows of the same days (same order as the files)."""
    from prediction.compare import protocol as P
    from prediction.compare import tasks as T
    rows = T.scored("next_tool", T.split(T.load("next_tool", P.VALIDATION_DAYS), P.VALIDATION_DAYS))
    assert len(rows) == len(ref["session"]) and all(r["session"] == s for r, s in zip(rows, ref["session"]))
    return np.array([r["harness"] for r in rows])


def next_tool_models(files):
    """02, 03: the four models on Brier, and on top-1 / top-3 accuracy."""
    ref = files["gbt_next_tool"]
    st, ss = ref["step"], ref["session"]
    rows = []
    for k, name, _ in NEXT_MODELS:
        f = files[k]
        vs = reduction(f["brier"], files["table_next_tool"]["brier"], st, ss, STEPS["next_tool"]) if k != "table_next_tool" else (0, 0, 0)
        rows.append((k, name, step_mean(f["brier"], st, STEPS["next_tool"]), step_mean(f["logloss"], st, STEPS["next_tool"]),
                     step_mean(f["top1_correct"], st, STEPS["next_tool"]), step_mean(f["top3_correct"], st, STEPS["next_tool"]), *vs))
    table("02_next_tool_models", ["model", "name", "brier", "logloss", "top1", "top3", "vs_predictor1", "ci_low", "ci_high"],
          [(k, n, *(round(x, 5) for x in rest)) for k, n, *rest in rows])

    fig, ax = plt.subplots(figsize=(9, 3.8))
    for i, (k, name, b, *_, vs, lo, hi) in enumerate(rows[::-1]):
        colour = dict((m, c) for m, _, c in NEXT_MODELS)[k]
        ax.barh(i, b, height=0.6, color=colour)
        note = "reference" if k == "table_next_tool" else f"{pct(vs)} vs predictor 1 ({pct(lo)} to {pct(hi)})"
        ax.text(b + 0.004, i, f"{b:.3f}   {note}", va="center", fontsize=10, color=INK)
    ax.set_yticks(range(len(rows)), [r[1] for r in rows[::-1]])
    ax.set_xlim(0.6, 0.86)
    ax.set_xlabel("Brier score (lower is better; a uniform guess scores 0.941)")
    ax.set_title("Next tool: gradient-boosted trees beat the table predictor by 2.9%")
    ax.grid(axis="y", visible=False)
    save(fig, "02_next_tool_brier", f"{WEEK_COMP}; {len(st):,} requests; mean over steps 3, 5, 10, 20. Axis starts at 0.6.")

    fig, ax = plt.subplots(figsize=(9, 3.8))
    w = 0.38
    for i, (k, name, _, _, t1, t3, *_) in enumerate(rows[::-1]):
        colour = dict((m, c) for m, _, c in NEXT_MODELS)[k]
        ax.barh(i + w / 2 + 0.01, t3, height=w, color=colour, alpha=0.45)
        ax.barh(i - w / 2 - 0.01, t1, height=w, color=colour)
        ax.text(t3 + 0.005, i + w / 2, f"top-3 {100 * t3:.1f}%", va="center", fontsize=9.5)
        ax.text(t1 + 0.005, i - w / 2, f"top-1 {100 * t1:.1f}%", va="center", fontsize=9.5)
    ax.set_yticks(range(len(rows)), [r[1] for r in rows[::-1]])
    ax.set_xlim(0, 0.9)
    ax.xaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1, decimals=0))
    ax.set_xlabel("Share of requests where the actual tool is the top guess (solid) or among the top three (light)")
    ax.set_title("Next tool: accuracy")
    ax.grid(axis="y", visible=False)
    save(fig, "03_next_tool_accuracy", f"{WEEK_COMP}; {len(st):,} requests; mean over steps 3, 5, 10, 20.")


def next_tool_by_step(files):
    """04: Brier at each decision step."""
    st = files["gbt_next_tool"]["step"]
    fig, ax = plt.subplots(figsize=(8, 4.5))
    out, ends = [], []
    for k, name, colour in NEXT_MODELS:
        y = [files[k]["brier"][st == t].mean() for t in STEPS["next_tool"]]
        out.append([k] + [round(v, 5) for v in y])
        ax.plot(range(4), y, "o-", color=colour, mec=SURFACE, mew=2, label=name)
        ends.append([y[-1], name])
    ends.sort()
    for a, b in zip(ends, ends[1:]):
        b[0] = max(b[0], a[0] + 0.0035)
    for y, name in ends:
        ax.text(3.1, y, name, va="center", fontsize=9.5, color=INK)
    table("04_next_tool_by_step", ["model"] + [f"step_{t}" for t in STEPS["next_tool"]], out)
    ax.set_xticks(range(4), [f"step {t}\n({(st == t).sum():,} rows)" for t in STEPS["next_tool"]])
    ax.set_xlim(-0.2, 4.3)
    ax.set_ylabel("Brier score (lower is better)")
    ax.set_title("Next tool: the trees lead at every step, most at step 10")
    ax.grid(axis="x", visible=False)
    save(fig, "04_next_tool_by_step", f"{WEEK_COMP}. Step = the request's position in its turn.")


def next_tool_by_harness(files, harness):
    """05: trees against predictor 1, per harness (rows pooled across steps)."""
    g, t, ss = files["gbt_next_tool"]["brier"], files["table_next_tool"]["brier"], files["gbt_next_tool"]["session"]
    rows = []
    for h in sorted(set(harness)):
        m = harness == h
        n_sess = len(set(ss[m]))
        if n_sess < 30:
            continue
        p, lo, hi = reduction(g[m], t[m], np.zeros(m.sum()), ss[m], (0,))
        rows.append((h, int(m.sum()), n_sess, p, lo, hi))
    allp = reduction(g, t, np.zeros(len(g)), ss, (0,))
    rows.sort(key=lambda r: r[3])
    table("05_next_tool_by_harness", ["harness", "rows", "sessions", "trees_vs_predictor1", "ci_low", "ci_high"],
          [(h, n, s, round(p, 5), round(lo, 5), round(hi, 5)) for h, n, s, p, lo, hi in rows])
    fig, ax = plt.subplots(figsize=(9, 0.5 * len(rows) + 1.6))
    for i, (h, n, s, p, lo, hi) in enumerate(rows):
        ax.plot([lo, hi], [i, i], color=TREES, lw=2.5, solid_capstyle="round")
        ax.plot(p, i, "o", color=TREES, ms=8, mec=SURFACE, mew=2)
    ax.axvline(0, color=INK2, lw=1)
    ax.axvline(allp[0], color=TREES, lw=1, ls=(0, (4, 3)))
    ax.set_ylim(-0.9, len(rows) - 0.5)
    ax.text(allp[0], -0.85, f" all harnesses {pct(allp[0])}", color=INK2, fontsize=9, va="bottom")
    ax.set_yticks(range(len(rows)), [f"{h}  ({s:,} sessions)" for h, _, s, *_ in rows])
    ax.xaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1, decimals=0))
    ax.set_xlabel("Brier reduction of the trees over predictor 1 (higher is better)")
    ax.set_title("Next tool: where the trees gain, by harness")
    ax.grid(axis="y", visible=False)
    save(fig, "05_next_tool_by_harness", f"{WEEK_COMP}; rows pooled across steps; harnesses with >= 30 sessions; "
                                         "95% bootstrap intervals over sessions.")


def next_tool_reliability(files):
    """06: does a top guess given p% come true p% of the time?"""
    edges = np.linspace(0, 1, 11)
    fig, axes = plt.subplots(1, 4, figsize=(13, 4.3), sharey=True, layout="constrained")
    out = []
    for ax, (k, name, colour) in zip(axes, NEXT_MODELS):
        p, c = files[k]["top1_p"], files[k]["top1_correct"]
        b = np.clip(np.digitize(p, edges) - 1, 0, 9)
        xs, ys, ns = [], [], []
        for j in range(10):
            m = b == j
            if m.sum() >= 50:
                xs.append(p[m].mean()); ys.append(c[m].mean()); ns.append(int(m.sum()))
                out.append((k, round(edges[j], 1), round(edges[j + 1], 1), int(m.sum()), round(p[m].mean(), 4), round(c[m].mean(), 4)))
        ece = sum(n * abs(x - y) for x, y, n in zip(xs, ys, ns)) / len(p)
        ax.plot([0, 1], [0, 1], color=MUTED, lw=1, ls=(0, (4, 3)))
        ax.plot(xs, ys, "o-", color=colour, mec=SURFACE, mew=2)
        ax.set_title(f"{name}\ncalibration error {ece:.3f}", fontsize=11)
        ax.set_xlim(0, 1); ax.set_ylim(0, 1); ax.set_aspect("equal")
        ax.set_xlabel("Top guess's probability")
    axes[0].set_ylabel("How often it was right")
    table("06_next_tool_reliability", ["model", "bin_low", "bin_high", "rows", "mean_probability", "share_correct"], out)
    fig.suptitle("Next tool: reliability of the top guess (on the dashed line = calibrated)", x=0.01, ha="left", fontweight="bold", fontsize=13)
    save(fig, "06_next_tool_reliability", f"{WEEK_COMP}; bins of width 0.1 with >= 50 rows; error = row-weighted mean gap.")


def next_tool_confusion(files):
    """07: which tools the trees mistake for which."""
    f = files["gbt_next_tool"]
    classes, counts = np.unique(f["actual"], return_counts=True)
    order = [c for _, c in sorted(zip(-counts, classes))]
    idx = {c: i for i, c in enumerate(order)}
    M = np.zeros((len(order), len(order)))
    for a, p in zip(f["actual"], f["top1"]):
        if p in idx:
            M[idx[a], idx[p]] += 1
    R = M / M.sum(axis=1, keepdims=True)
    table("07_next_tool_confusion", ["actual \\ top guess"] + [label(c) for c in order] + ["rows"],
          [[label(c)] + [round(x, 4) for x in R[i]] + [int(M[i].sum())] for i, c in enumerate(order)])
    blues = matplotlib.colors.LinearSegmentedColormap.from_list("b", ["#fcfcfb", "#cde2fb", "#86b6ef", "#3987e5", "#1c5cab", "#0d366b"])
    fig, ax = plt.subplots(figsize=(10, 8.5))
    ax.imshow(R, cmap=blues, vmin=0, vmax=1)
    for i in range(len(order)):
        for j in range(len(order)):
            if R[i, j] >= 0.05:
                ax.text(j, i, f"{100 * R[i, j]:.0f}", ha="center", va="center", fontsize=8, color=SURFACE if R[i, j] > 0.5 else INK)
    ax.set_xticks(range(len(order)), [label(c) for c in order], rotation=50, ha="right")
    ax.set_yticks(range(len(order)), [f"{label(c)} ({int(M[i].sum()):,})" for i, c in enumerate(order)])
    ax.set_xlabel("Trees' top guess"); ax.set_ylabel("Actual next tool (rows)")
    ax.grid(False)
    ax.set_title("Next tool: what the trees guess, for each actual tool (% of the row; cells >= 5% labelled)")
    save(fig, "07_next_tool_confusion", f"{WEEK_COMP}; gradient-boosted trees; rows ordered by frequency.")


def feature_importance():
    """08: shuffle importance of the trees' features."""
    d = json.load(open(os.path.join(COMP, "gbt_next_tool_internals.json")))
    names = {"prev1_cat": "previous tool", "prev2_cat": "tool 2 back", "prev3_cat": "tool 3 back", "harness": "harness",
             "model": "LLM", "dom": "most-used tool this turn", "prev1_finish": "previous finish reason", "step": "step",
             "prev1_errors": "previous round's errors", "prev1_width": "previous round's width (tools at once)",
             "prev1_result_tokens": "previous result size (tokens)"}
    imp = d["shuffle_importance"]
    items = list(imp["by_feature"].items())[::-1]
    table("08_feature_importance", ["feature", "brier_rise", "relative", "sd", "gain_share"],
          [(f, round(v["brier_rise"], 5), round(v["relative"], 5), round(v["sd"], 5), round(d["validated_model"]["usage"][f]["gain_share"], 5))
           for f, v in items[::-1]])
    used_by_table = {"prev1_cat", "prev2_cat", "prev3_cat", "harness", "dom"}
    fig, ax = plt.subplots(figsize=(9, 4.8))
    for i, (f, v) in enumerate(items):
        ax.barh(i, v["relative"], height=0.62, color=TREES if f not in used_by_table else "#86b6ef")
        ax.text(v["relative"] + 0.003, i, f"+{100 * v['relative']:.1f}%", va="center", fontsize=9.5)
    ax.set_yticks(range(len(items)), [names[f] for f, _ in items])
    ax.xaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1, decimals=0))
    ax.set_xlabel("Rise in Brier when the feature is shuffled (higher = the model relies on it more)")
    ax.set_title("Next tool: what the trees use (light = also in predictor 1's table)")
    ax.grid(axis="y", visible=False)
    save(fig, "08_feature_importance", f"Trees fitted on May 17 - Aug 15, scored on Aug 16 - 22 ({imp['rows']:,} requests), "
                                       f"{imp['repeats']} shuffles per feature.")


def time_calibration():
    """09: are the time forecasts' percentiles honest?"""
    du, tl, on = (read(os.path.join(PRED, f)) for f in ("tool_duration.csv", "time_left.csv", "time_left_online.csv"))
    panels = [("Predictor 2: tool duration", du, "model", "actual_s", "model_p10_s", "model_p50_s", "model_p90_s", "model_cdf_below_actual", "model_cdf_at_actual", TABLE),
              ("Predictor 3: time left, turn start", tl, "model", "rem_path_s_actual", "rem_path_s_model_p10", "rem_path_s_model_p50", "rem_path_s_model_p90",
               "rem_path_s_model_cdf_below_actual", "rem_path_s_model_cdf_at_actual", TABLE),
              ("Combined online time left", on, "comb", "actual_s", "comb_p10_s", "comb_p50_s", "comb_p90_s", "comb_cdf_below_actual", "comb_cdf_at_actual", COMBINED)]
    fig, axes = plt.subplots(1, 3, figsize=(13, 4.5), sharey=True, layout="constrained")
    out = []
    for ax, (name, f, _, y, p10, p50, p90, lo, hi, colour) in zip(axes, panels):
        u = pit(f[lo], f[hi])
        h = np.histogram(u, bins=10, range=(0, 1))[0] / len(u)
        ax.bar(np.arange(10) / 10 + 0.05, h, width=0.096, color=colour)
        ax.axhline(0.1, color=INK2, lw=1, ls=(0, (4, 3)))
        cov = [float((f[y] < f[p]).mean()) for p in (p10, p50, p90)]
        out.append((name, len(u), *(round(c, 4) for c in cov)))
        ax.set_title(f"{name}\nbelow p10 / p50 / p90: {100 * cov[0]:.0f} / {100 * cov[1]:.0f} / {100 * cov[2]:.0f}%", fontsize=11)
        ax.set_xlabel("Actual's place in the forecast (0 = below all)")
        ax.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1, decimals=0))
        ax.grid(axis="x", visible=False)
    axes[0].set_ylabel("Share of rows")
    table("09_time_calibration", ["forecast", "rows", "below_p10", "below_p50", "below_p90"], out)
    fig.suptitle("Time forecasts: calibration (flat at the dashed 10% line = calibrated; ideal below p10 / p50 / p90 = 10 / 50 / 90%)",
                 x=0.01, ha="left", fontweight="bold", fontsize=13)
    save(fig, "09_time_calibration", f"{WEEK_GATES}; randomised probability integral transform.")


def time_left_by_length():
    """10: forecast against actual time left, binned by the actual."""
    tl = read(os.path.join(PRED, "time_left.csv"))
    y = tl["rem_path_s_actual"]
    edges = np.logspace(np.log10(max(y[y > 0].min(), 1)), np.log10(y.max()) + 1e-9, 11)
    b = np.digitize(y, edges) - 1
    fig, ax = plt.subplots(figsize=(8, 6))
    ax.scatter(np.maximum(y, 1), np.maximum(tl["rem_path_s_model_p50"], 1), s=6, color=TABLE, alpha=0.15, lw=0)
    out = []
    for kind, colour, name in (("model", TABLE, "Predictor 3"), ("base", BASE, "Baseline (turn index)")):
        xs, med, p10, p90 = [], [], [], []
        for j in range(10):
            m = b == j
            if m.sum() >= 20:
                xs.append(np.median(y[m])); med.append(np.median(tl[f"rem_path_s_{kind}_p50"][m]))
                p10.append(np.median(tl[f"rem_path_s_{kind}_p10"][m])); p90.append(np.median(tl[f"rem_path_s_{kind}_p90"][m]))
                out.append((kind, round(edges[j], 1), round(edges[j + 1], 1), int(m.sum()), round(xs[-1], 1), round(med[-1], 1),
                            round(p10[-1], 1), round(p90[-1], 1), round(float((y[m] < tl[f"rem_path_s_{kind}_p90"][m]).mean()), 4)))
        if kind == "model":
            ax.fill_between(xs, p10, p90, color=colour, alpha=0.15, lw=0)
        ax.plot(xs, med, "o-", color=colour, mec=SURFACE, mew=2, label=f"{name}: median forecast (p50)" + (", p10-p90 band" if kind == "model" else ""))
    lim = (1, y.max() * 1.5)
    ax.plot(lim, lim, color=INK2, lw=1, ls=(0, (4, 3)), label="forecast = actual")
    ax.set_xscale("log"); ax.set_yscale("log"); ax.set_xlim(lim); ax.set_ylim(lim)
    ax.set_xlabel("Actual time left in the session (s, log scale)"); ax.set_ylabel("Forecast (s, log scale)")
    ax.legend(loc="upper left", fontsize=9.5)
    ax.set_title("Time left: forecasts flatten toward the typical session")
    table("10_time_left_by_length", ["forecast", "bin_low_s", "bin_high_s", "rows", "actual_median_s", "p50_median_s",
                                     "p10_median_s", "p90_median_s", "share_below_p90"], out)
    save(fig, "10_time_left_by_length", f"{WEEK_GATES}; {len(y):,} turn starts; dots = predictor 3 per turn; "
                                        "lines = medians within bins of the actual (>= 20 rows).")


def time_left_ranking():
    """11: does the forecast put two sessions in the right shortest-first order?"""
    tl = read(os.path.join(PRED, "time_left.csv"))
    y = tl["rem_path_s_actual"]
    preds = (("Predictor 3 (mean)", tl["rem_path_s_model_mean"], TABLE), ("Baseline (turn index)", tl["rem_path_s_base_mean"], BASE),
             ("User's past mean session", tl["user_mean_session_s"], "#c3c2b7"))
    gaps = ((1, "all pairs"), (2, "actual differs >= 2x"), (10, "actual differs >= 10x"))
    groups = defaultdict(list)
    for i, key in enumerate(zip(tl["day"], tl["turn"])):
        groups[key].append(i)
    res = {(n, g, s): [0.0, 0] for n, _, _ in preds for g, _ in gaps for s in ("common", "own")}
    for idx in groups.values():
        idx = np.array(idx)
        a = y[idx]
        i, j = np.triu_indices(len(idx), 1)
        ratio = np.maximum(a[i], a[j]) / np.maximum(np.minimum(a[i], a[j]), 1e-9)
        keep = a[i] != a[j]
        common = keep & np.all([~np.isnan(p[idx][i]) & ~np.isnan(p[idx][j]) for _, p, _ in preds], axis=0)
        for n, p, _ in preds:
            q = p[idx]
            own = keep & ~np.isnan(q[i]) & ~np.isnan(q[j])
            score = np.where(q[i] == q[j], 0.5, ((q[i] < q[j]) == (a[i] < a[j])).astype(float))
            for g, _ in gaps:
                for s, ok in (("common", common), ("own", own)):
                    m = ok & (ratio >= g)
                    res[(n, g, s)][0] += score[m].sum(); res[(n, g, s)][1] += int(m.sum())
    out = [(n, gl, s, c, round(v / c, 4)) for n, _, _ in preds for g, gl in gaps for s in ("common", "own") for v, c in [res[(n, g, s)]]]
    table("11_time_left_ranking", ["forecast", "pairs", "pair_set", "pair_count", "share_ordered_right"], out)
    res = {(n, g): res[(n, g, "common")] for n, _, _ in preds for g, _ in gaps}
    fig, ax = plt.subplots(figsize=(9, 4.3))
    w = 0.26
    for k, (n, _, colour) in enumerate(preds):
        vals = [res[(n, g)][0] / res[(n, g)][1] for g, _ in gaps]
        xs = np.arange(len(gaps)) + (k - 1) * (w + 0.02)
        ax.bar(xs, vals, width=w, color=colour, label=n)
        for x, v in zip(xs, vals):
            ax.text(x, v + 0.01, f"{100 * v:.0f}%", ha="center", fontsize=9.5)
    ax.axhline(0.5, color=INK2, lw=1, ls=(0, (4, 3)))
    ax.text(-0.42, 0.505, "coin flip", fontsize=9, color=INK2, ha="left", va="bottom")
    ax.set_xticks(range(len(gaps)), [f"{gl}\n({res[(preds[0][0], g)][1]:,} pairs)" for g, gl in gaps])
    ax.set_ylim(0.4, 0.8); ax.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1, decimals=0))
    ax.set_ylabel("Pairs put in the right order")
    ax.legend(loc="upper left", fontsize=9.5, ncol=3)
    ax.set_title("Time left: ordering sessions shortest-first (what a shortest-job-first scheduler needs)")
    ax.grid(axis="x", visible=False)
    save(fig, "11_time_left_ranking", f"{WEEK_GATES}; pairs of turn starts on the same day at the same turn index whose users "
                                      "have a history; ties in the forecast count half. Axis starts at 40%.")


def combined_by_step():
    """12: the online forecast against user history, and predictor 3 alone, at each step of the turn."""
    on = read(os.path.join(PRED, "time_left_online.csv"))
    fig, ax = plt.subplots(figsize=(8, 4.5))
    out = []
    for kind, colour, name in (("comb", COMBINED, "Combined (predictors 1 + 2 + 3)"), ("p3", TABLE, "Predictor 3 alone")):
        vals = []
        for t in STEPS["online"]:
            m = on["step"] == t
            vals.append(reduction(on[f"{kind}_crps_s"][m], on["hist_crps_s"][m], np.zeros(m.sum()), on["session"][m], (0,)))
            out.append((kind, t, int(m.sum()), *(round(v, 5) for v in vals[-1])))
        xs = np.arange(len(vals)) + (-0.08 if kind == "comb" else 0.08)
        ax.errorbar(xs, [v[0] for v in vals], yerr=[[v[0] - v[1] for v in vals], [v[2] - v[0] for v in vals]], fmt="o-",
                    color=colour, mec=SURFACE, mew=2, capsize=0, elinewidth=1.5, label=name)
    table("12_combined_by_step", ["forecast", "step", "rows", "reduction_vs_history", "ci_low", "ci_high"], out)
    ax.axhline(0, color=INK2, lw=1)
    ax.set_xticks(range(len(STEPS["online"])), [f"step {t}" for t in STEPS["online"]])
    ax.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1, decimals=0))
    ax.set_ylabel("CRPS reduction against the history baseline")
    ax.set_ylim(-0.04, 0.2)
    ax.legend(loc="upper left", fontsize=9.5)
    ax.set_title("Online time left: predictors 1 and 2 add nothing over predictor 3")
    ax.grid(axis="x", visible=False)
    save(fig, "12_combined_by_step", f"{WEEK_GATES}; step = requests into the turn; 95% bootstrap intervals over sessions. "
                                     "History baseline: step + previous-tool table, turn-index table for later turns.")


def combined_attribution():
    """13: where the combined forecast's gain comes from: each component's added reduction, and how the actual time
    left splits between the rest of the current turn (predictors 1 + 2) and the later turns (predictor 3)."""
    on = read(os.path.join(PRED, "time_left_online.csv"))
    st, ss = on["step"], on["session"]
    pairs = (("comb", "hist", "All three, against the baseline", COMBINED),
             ("p3", "hist", "Predictor 3 alone, against the baseline", TABLE),
             ("comb", "p3", "Adding predictors 1 + 2 to predictor 3", BASE))
    res = [(n, c, reduction(on[f"{a}_crps_s"], on[f"{b}_crps_s"], st, ss, STEPS["online"])) for a, b, n, c in pairs]
    rest = [on["actual_rest_of_turn_s"][st == t].sum() / on["actual_s"][st == t].sum() for t in STEPS["online"]]
    table("13_combined_attribution", ["comparison", "reduction", "ci_low", "ci_high"],
          [(n, *(round(v, 5) for v in r)) for n, _, r in res]
          + [(f"share of actual time left in the rest of the turn, step {t}", round(s, 4), "", "") for t, s in zip(STEPS["online"], rest)])
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(12, 4.2), gridspec_kw={"width_ratios": [1.25, 1]})
    for i, (n, c, (p, lo, hi)) in enumerate(res[::-1]):
        a1.plot([lo, hi], [i, i], color=c, lw=2.5, solid_capstyle="round")
        a1.plot(p, i, "o", color=c, ms=9, mec=SURFACE, mew=2)
        a1.text(hi + 0.004, i, f"{pct(p)}  ({pct(lo)} to {pct(hi)})", va="center", fontsize=9.5, color=INK)
    a1.axvline(0, color=INK2, lw=1)
    a1.set_yticks(range(len(res)), [n for n, _, _ in res[::-1]])
    a1.set_xlim(-0.03, 0.2)
    a1.set_ylim(-0.5, len(res) - 0.5)
    a1.xaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1, decimals=0))
    a1.set_xlabel("CRPS reduction (higher is better)")
    a1.set_title("Predictor 3 accounts for the whole gain")
    a1.grid(axis="y", visible=False)
    x = np.arange(len(rest))
    a2.bar(x, rest, color=COMBINED, width=0.6, label="rest of this turn (predictors 1 + 2)")
    a2.bar(x, [1 - r for r in rest], bottom=rest, color=TABLE, width=0.6, label="later turns (predictor 3)",
           edgecolor=SURFACE, linewidth=2)
    for i, r in enumerate(rest):
        a2.text(i, r / 2, f"{100 * r:.0f}%", ha="center", va="center", fontsize=9, color="white")
    a2.set_xticks(x, [f"step {t}" for t in STEPS["online"]])
    a2.set_ylim(0, 1.18)
    a2.set_yticks([0, 0.25, 0.5, 0.75, 1])
    a2.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1, decimals=0))
    a2.set_ylabel("Share of actual time left")
    a2.legend(loc="upper center", ncol=2, fontsize=8.5, bbox_to_anchor=(0.5, 1.0))
    a2.set_title("Most of the time left is in later turns")
    a2.grid(axis="x", visible=False)
    fig.tight_layout()
    save(fig, "13_combined_attribution", f"{WEEK_GATES}; reductions averaged over steps 0, 1, 2, 5, 10 with 95% bootstrap "
                                         "intervals over sessions; shares are of the summed actual seconds at each step.")


def duration_crps():
    """15: tool duration on the comparison's validation week: every validated challenger, predictor 2 and the category table
    (as 02 for the next tool). Drawn from the saved results (the runner keeps per-row scores for the challenger only); each
    challenger's run scored predictor 2 and the category table on the same rows, and those scores agree across runs."""
    folder = "prediction/compare/results/tool_duration"
    found = [(name, label, colour, json.load(open(os.path.join(folder, f"{name}.json"))))
             for name, label, colour in DURATION_MODELS if os.path.exists(os.path.join(folder, f"{name}.json"))]
    first = found[0][3]
    ref_name, base_name = first["vs_reference"]["against"], first["vs_baseline"]["against"]
    challengers = sorted(found, key=lambda x: x[3]["summary"]["crps"])
    rows = [(label, d["summary"]["crps"], colour,
             f"{pct(d['vs_reference']['reduction'])} vs predictor 2 ({pct(d['vs_reference']['ci'][0])} to {pct(d['vs_reference']['ci'][1])})",
             d) for _, label, colour, d in challengers]
    rows.append(("Predictor 2 (table)", first["scored_alongside"][ref_name], TABLE, "reference", None))
    rows.sort(key=lambda r: r[1])
    rows.append(("Baseline (tool category)", first["scored_alongside"][base_name], BASE, "baseline", None))
    table("15_duration_crps", ["model", "crps_s", "vs_predictor2", "ci_low", "ci_high", "vs_category", "ci_low", "ci_high"],
          [(n, round(c, 4), *(() if d is None else (round(d["vs_reference"]["reduction"], 5), *np.round(d["vs_reference"]["ci"], 5),
                                                    round(d["vs_baseline"]["reduction"], 5), *np.round(d["vs_baseline"]["ci"], 5))))
           for n, c, _, _, d in rows])
    fig, ax = plt.subplots(figsize=(9.5, 0.75 * len(rows) + 1.0))
    for i, (_, c, colour, note, _) in enumerate(rows[::-1]):
        ax.barh(i, c, height=0.6, color=colour)
        ax.text(c + 0.06, i, f"{c:.2f} s   {note}", va="center", fontsize=10, color=INK)
    ax.set_yticks(range(len(rows)), [r[0] for r in rows[::-1]])
    ax.set_xlim(10, 17)
    ax.set_xlabel("CRPS of the round-time forecast, seconds (lower is better)")
    best = challengers[0]
    ax.set_title(f"Tool duration: {best[1].lower()} lead, {pct(best[3]['vs_reference']['reduction'])} over the table predictor")
    ax.grid(axis="y", visible=False)
    save(fig, "15_duration_crps", f"{WEEK_COMP}; {first['summary']['rows']:,} tool rounds; mean over steps 1, 2, 5, 10, 20; "
                                  "95% bootstrap intervals over sessions; every model on the same rows. Axis starts at 10 s.")


def duration_trees():
    """14: the tool-duration trees: what they rely on (shuffle importance) and where they beat predictor 2 (by tool)."""
    folder = os.path.join(os.path.dirname(COMP), "tool_duration")
    path = os.path.join(folder, "gbt_duration_internals.json")
    if not os.path.exists(path):
        print("  14_duration_trees skipped: run python -m prediction.compare.explain_gbt --model gbt_duration first")
        return
    d = json.load(open(path))
    names = {"cat": "this round's tool", "cat2": "previous round's tool", "cat3": "tool 2 rounds back", "harness": "harness",
             "model": "LLM", "finish": "response's finish reason", "step": "step", "width": "tools in this round",
             "samecat": "same tool's last time this session", "prevdur": "previous round's time",
             "completion": "response's output tokens", "gen_s": "response's generation time",
             "prev_result_tokens": "previous result size", "prev_errors": "previous round's errors",
             "turn_stall_s": "round time so far this turn", "sess_wall_s": "session's mean turn time",
             "user_work_s": "user's mean work per turn"}
    in_table = {"cat", "samecat", "prevdur"}
    imp = d["shuffle_importance"]
    items = list(imp["by_feature"].items())[::-1]
    tr = read(os.path.join(folder, "gbt_duration_tune_rows.csv"))
    cats, counts = np.unique(tr["cat"], return_counts=True)
    keep = [c for c, n in sorted(zip(cats, counts), key=lambda x: -x[1]) if n >= 300]
    by_cat = []
    for c in ["all tools"] + keep:
        m = np.ones(len(tr["cat"]), bool) if c == "all tools" else tr["cat"] == c
        by_cat.append((c, int(m.sum()), *reduction(tr["trees_crps_s"][m], tr["p2_crps_s"][m], np.zeros(m.sum()), tr["session"][m], (0,))))
    table("14_duration_trees", ["kind", "name", "value", "ci_low", "ci_high", "rows"],
          [("shuffle_importance", f, round(v["relative"], 5), "", "", imp["rows"]) for f, v in items[::-1]]
          + [("reduction_vs_p2_pooled", c, round(p, 5), round(lo, 5), round(hi, 5), n) for c, n, p, lo, hi in by_cat])
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(13, 5.6), gridspec_kw={"width_ratios": [1.1, 1]})
    for i, (f, v) in enumerate(items):
        a1.barh(i, v["relative"], height=0.62, color="#86b6ef" if f in in_table else TREES)
        a1.text(max(v["relative"], 0) + 0.003, i, f"{100 * v['relative']:+.1f}%", va="center", fontsize=9)
    a1.set_yticks(range(len(items)), [names[f] for f, _ in items])
    a1.xaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1, decimals=0))
    a1.set_xlim(right=max(v["relative"] for _, v in items) * 1.22)
    a1.set_xlabel("Rise in CRPS when the feature is shuffled")
    a1.set_title("What the trees use (light = also in predictor 2's table)", fontsize=12)
    a1.grid(axis="y", visible=False)
    rows_ = by_cat[::-1]
    for i, (c, _, p, lo, hi) in enumerate(rows_):
        colour = INK if c == "all tools" else TREES
        a2.plot([lo, hi], [i, i], color=colour, lw=2.2, solid_capstyle="round")
        a2.plot(p, i, "o", color=colour, ms=8, mec=SURFACE, mew=2)
    a2.axvline(0, color=INK2, lw=1)
    a2.set_yticks(range(len(rows_)), [f"{c}  ({n:,})" for c, n, *_ in rows_])
    a2.xaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1, decimals=0))
    a2.set_xlabel("CRPS reduction of the trees over predictor 2 (rows pooled across steps)")
    a2.set_title("Where the trees beat predictor 2, by tool", fontsize=12)
    a2.grid(axis="y", visible=False)
    fig.tight_layout()
    save(fig, "14_duration_trees", f"Trees and tables fitted on May 17 - Aug 15, scored on Aug 16 - 22 ({imp['rows']:,} rounds; the "
                                   f"validation week is not read); {imp['repeats']} shuffles per feature; 95% bootstrap intervals over sessions.")


def main():
    print(f"writing to {OUT}/figures and {OUT}/tables")
    gates()
    files = next_tool_files()
    next_tool_models(files)
    next_tool_by_step(files)
    next_tool_by_harness(files, harness_of(files["gbt_next_tool"]))
    next_tool_reliability(files)
    next_tool_confusion(files)
    feature_importance()
    time_calibration()
    time_left_by_length()
    time_left_ranking()
    combined_by_step()
    combined_attribution()
    duration_trees()
    duration_crps()


if __name__ == "__main__":
    main()
