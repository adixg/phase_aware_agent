"""Report figure: the simulator against real vLLM on an L40S.
(a) mean session time of the two pressure runs (Nov 24: 7290466 recompute, 7290468 vLLM CPU offload): real vLLM, the
    slot engine and the fitted step engine; (b) sessions on time for each policy run on real vLLM (jobs 7418270-78,
    scored by scripts/compare_vllm_edf.py) against the step engine's prediction (scripts/predict_vllm_policies.py).

    ~/.venvs/viz/bin/python scripts/report_validation_figure.py OUT.png
"""
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

INK, MUT = "#151515", "#666666"
REAL, STEP, SLOT = "#2f6fdf", "#e4572e", "#9aa3ad"
runs = ["recompute\n(job 7290466)", "vLLM CPU offload\n(job 7290468)"]
real, step = [1952, 1848], [1899, 1789]
slot = [round(1952 * 1.276), round(1848 * 1.277)]
pol = [("vLLM default (FCFS)", 5.2, 5.2), ("LAS (Autellix-style)", 22.9, 26.0), ("SRPT", 74.0, 81.2),
       ("Continuum*", 75.0, 82.3), ("CacheWise*", 79.2, 85.4), ("EDF", 99.0, 100.0), ("Least slack", 100.0, 95.8),
       ("EDF + give-up, rollout", 100.0, 100.0), ("EDF + give-up, perfect", 97.9, 100.0)]

plt.rcParams.update({"font.size": 12, "axes.edgecolor": "#bbbbbb", "axes.labelcolor": INK, "xtick.color": INK, "ytick.color": INK})
fig, (a, b) = plt.subplots(1, 2, figsize=(14, 5.2), gridspec_kw={"width_ratios": [1, 1.6]})
w = 0.26
for k, (name, vals, c) in enumerate((("real vLLM", real, REAL), ("step engine (fitted)", step, STEP), ("slot engine", slot, SLOT))):
    xs = [i + (k - 1) * w for i in range(2)]
    a.bar(xs, vals, w, color=c, label=name)
    for x, v, r in zip(xs, vals, real):
        a.text(x, v + 30, f"{v:,}" + ("" if name == "real vLLM" else f"\n{100 * (v - r) / r:+.1f}%"), ha="center", va="bottom", fontsize=10, color=INK)
a.set_xticks(range(2)); a.set_xticklabels(runs)
a.set_ylabel("mean session time (s)"); a.set_ylim(0, 3500)
a.set_title("(a) Session time, 96 sessions, 3,936 requests", loc="left", fontsize=13, color=INK)
a.legend(frameon=False, loc="upper center", ncol=3, fontsize=10.5)
for s in ("top", "right"):
    a.spines[s].set_visible(False); b.spines[s].set_visible(False)

ys = range(len(pol))[::-1]
for y, (n, r, p) in zip(ys, pol):
    b.plot([r, p], [y, y], color="#cccccc", lw=2, zorder=1)
b.scatter([p[1] for p in pol], ys, s=90, color=REAL, label="real vLLM", zorder=3)
b.scatter([p[2] for p in pol], ys, s=90, marker="D", facecolor="white", edgecolor=STEP, linewidth=2, label="step engine prediction", zorder=2)
for y, (n, r, p) in zip(ys, pol):
    b.text(106, y, f"{r:.1f} / {p:.1f}", va="center", fontsize=10, color=MUT)
b.set_yticks(list(ys)); b.set_yticklabels([p[0] for p in pol])
b.set_xlim(0, 124); b.set_xticks(range(0, 101, 20))
b.set_xlabel("sessions on time (%), deadline 4x")
b.set_title("(b) Every policy on real vLLM vs the simulator's prediction", loc="left", fontsize=13, color=INK)
b.legend(frameon=False, loc="center", bbox_to_anchor=(0.45, 0.5), fontsize=10.5)
fig.text(0.01, 0.01, "One L40S, Qwen2.5-7B-Instruct, vLLM 0.31, 125K-token KV pool, 8 concurrent requests, FreeInference Aug 16 (tokens and times / 16).\n"
         "*Order only: Continuum's pins and CacheWise's eviction rule cannot run in vLLM.", fontsize=9.5, color=MUT)
fig.tight_layout(rect=(0, 0.07, 1, 1))
fig.savefig(sys.argv[1], dpi=200, facecolor="white")
print("written", sys.argv[1])
