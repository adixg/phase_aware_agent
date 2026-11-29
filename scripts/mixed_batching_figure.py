"""A figure of vLLM's mixed batching (chunked prefill) with the step times of the fitted L40S profile: four requests
decode while a 6K-token prompt arrives; its chunks share the steps, and every decoder's step stretches.

    ~/.venvs/viz/bin/python scripts/mixed_batching_figure.py OUT.png
"""

from __future__ import annotations

import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle

# L40S fit (analysis/replay/run_gate.py, l40s_steps)
STEP, PRE, ATTN, SEQ, KV, BUDGET, MIX = 20.17, 0.0630, 2.290, 0.102, 0.0768, 2048, 1.08
DECODERS, CONTEXT, PROMPT = 4, 30000, 6000
COLORS = ["#2f6fdf", "#29a35a", "#9b51e0", "#d4a017"]
PROMPT_COLOR, INK, MUT, RED = "#e4572e", "#151515", "#666666", "#e4002b"


def steps():
    """(duration ms, prompt tokens in the step) for 3 decode-only steps, the prompt's chunks, then 3 more."""
    base = STEP + SEQ * DECODERS + KV * DECODERS * CONTEXT / 1000
    out = [(base, 0)] * 3
    done = 0
    while done < PROMPT:
        g = min(PROMPT - done, BUDGET - DECODERS)
        out.append((base + MIX * (PRE * g + ATTN * g * (done + g / 2) / 1e6), g))
        done += g
    return out + [(base, 0)] * 3


def main():
    out = sys.argv[1] if len(sys.argv) > 1 else "mixed_batching.png"
    st = steps()
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 13})
    fig, ax = plt.subplots(figsize=(14, 7.2), dpi=120)
    rows = [f"Request {i + 1} (decoding, {CONTEXT // 1000}K context)" for i in range(DECODERS)] + [f"New prompt ({PROMPT // 1000}K tokens)"]
    t = 0.0
    for k, (dur, g) in enumerate(st):
        ax.add_patch(Rectangle((t, -0.6), dur, len(rows) + 0.2, color="#f3f3f3" if k % 2 else "#e9e9e9", zorder=0))
        for i in range(DECODERS):                       # one output token per request per step
            ax.add_patch(Rectangle((t + dur - 6, len(rows) - 1 - i - 0.28), 6, 0.56, color=COLORS[i], zorder=2))
        if g:
            ax.add_patch(Rectangle((t + 2, -0.3), dur - 4, 0.6, color=PROMPT_COLOR, zorder=2))
            ax.text(t + dur / 2, 0, f"chunk {g:,} tokens", ha="center", va="center", color="white", fontsize=11, zorder=3)
        if g:
            ax.text(t + dur / 2, len(rows) - 0.25, f"{dur:.0f} ms", ha="center", va="bottom", fontsize=10.5, color=RED)
        elif k in (0, len(st) - 3):                     # one label per run of three decode-only steps
            ax.text(t + 1.5 * dur, len(rows) - 0.25, f"3 steps x {dur:.0f} ms", ha="center", va="bottom", fontsize=10.5, color=MUT)
        t += dur
    ax.set_xlim(0, t)
    ax.set_ylim(-0.7, len(rows) + 0.45)
    ax.set_yticks(range(len(rows)))
    ax.set_yticklabels(list(reversed(rows)))
    ax.set_xlabel("time (ms)")
    for s in ("top", "right", "left"):
        ax.spines[s].set_visible(False)
    ax.tick_params(axis="y", length=0)
    base = st[0][0]
    slow = max(d for d, g in st if g)
    fig.suptitle("Mixed batching in vLLM: prompt chunks and decoding share every step", x=0.02, ha="left",
                 fontsize=19, fontweight="bold", color=INK)
    fig.text(0.02, 0.905, f"Each step: every decoding request adds one token (small squares), and prompt chunks fill the rest of a "
             f"{BUDGET:,}-token budget. While the new prompt is\ncomputed, steps take {slow:.0f} ms instead of {base:.0f} ms, so the four "
             f"decoding requests produce tokens about {slow / base:.0f}x slower. Step times from the fitted L40S profile.",
             ha="left", va="top", fontsize=12.5, color=MUT)
    fig.subplots_adjust(left=0.25, right=0.98, top=0.8, bottom=0.1)
    fig.savefig(out, facecolor="white")
    print(out)


if __name__ == "__main__":
    main()
