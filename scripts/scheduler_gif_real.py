"""An animated GIF of the replay simulator itself: real FreeInference sessions on the validated L40S step engine
(8 running requests, its 457,824-token KV pool, a CPU tier of 3.2x), scheduled by EDF + LRU, over the busiest
--minutes of one day. Every frame is the simulator's own state at that moment; the decision log is its own trace.

    PYTHONPATH=. ~/.venvs/viz/bin/python scripts/scheduler_gif_real.py OUT.gif [--day 2026-08-26]

Needs Pillow and the replay's dependencies (numpy, orjson) in one environment.
"""

from __future__ import annotations

import argparse
import math

from PIL import Image, ImageDraw, ImageFont

from analysis.replay.burst_eval import config, find_compress_load
from analysis.replay.run_gate import PROFILES, TRAIN_DAYS, load
from analysis.replay.sim import Cheap, Simulator

W, H = 1200, 700
FONT = "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"
BOLD = "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"
COLORS = ["#2f6fdf", "#e4572e", "#29a35a", "#9b51e0", "#d4a017", "#17a2b8", "#c2185b", "#5d6d7e", "#8d6e63", "#00897b"]
INK, MUT, RULE, BG, RED = "#151515", "#666666", "#d6d6d6", "#ffffff", "#e4002b"
TONE = {"cpu": "#2f6fdf", "drop": RED, "edf": "#9b51e0", "ok": "#29a35a", "bad": RED, "info": INK}


def build(day: str, load_level: float, scale: float):
    gpu = PROFILES["l40s_steps"]
    train = [s for d in TRAIN_DAYS for s in load("data/freeinference/compact", d, gpu, reply="fixed:5", unit="session")]
    cheap = Cheap(train, gpu)
    del train
    sessions = load("data/freeinference/compact", day, gpu, reply="fixed:5", unit="session")
    compress, _ = find_compress_load(sessions, gpu, 8, load_level)
    task = dict(engine="steps", tier="CPU tier 3.2x, shared link", scheduler="EDF + LRU", kv=457824.0, slots=8,
                scale=scale, burst=1.0, window=3600.0)
    return sessions, config(task, compress), cheap


def busiest_window(sessions, cfg, cheap, minutes: float) -> float:
    """Start of the window with the most calls started, among windows where no call's prompt exceeds 80% of the KV
    pool (a first pass; such prompts take the whole pool on a real GPU, or do not fit at all)."""
    sim = Simulator(sessions, cfg, cheap)
    sim.trace = []
    sim.run()
    starts = [(t, d["gpu"] + d["cpu"] + d["recompute"] + d["new"]) for t, kind, _, d in sim.trace if kind == "start"]
    span, best, best_t = minutes * 60, -1, starts[0][0]
    t0, t1 = starts[0][0], starts[-1][0]
    for k in range(int((t1 - t0 - span) / 30) + 1):
        a = t0 + k * 30
        inside = [p for t, p in starts if a <= t < a + span]
        if inside and max(inside) <= 0.8 * cfg.kv_tokens and len(inside) > best:
            best, best_t = len(inside), a
    return best_t


def record(sessions, cfg, cheap, start: float, minutes: float, every: float):
    frames, nxt, end = [], start, start + minutes * 60
    sim = Simulator(sessions, cfg, cheap)
    sim.trace = []

    def snap(s, now):
        nonlocal nxt
        while nxt < now and nxt <= end:
            runs = []
            for idx, r in s.runs.items():
                phase = "reloading cache" if r.ready > nxt else ("computing prompt" if r.pre > 0 else "writing answer")
                runs.append((idx, phase, r.pre))
            ready = sorted(s.ready)
            frames.append({"t": nxt, "runs": runs,
                           "ready": [(x[2], s.states[x[2]].deadline) for x in ready], "demoted": len(s.demoted),
                           "gpu": {st.idx: st.resident for st in s.states if st.resident > 0},
                           "cpu": {st.idx: st.cpu for st in s.states if st.cpu > 0},
                           "running": set(s.runs)})
            nxt += every

    sim.recorder = snap
    sim.run()
    return frames, [e for e in sim.trace if start <= e[0] <= end], sim


def messages(trace, name):
    """The trace as readable lines; evictions for one start are merged into one line."""
    out, i = [], 0
    while i < len(trace):
        t, kind, idx, d = trace[i]
        if kind == "evict":
            j, cpu, lost = i, [], []
            while j < len(trace) and trace[j][1] == "evict" and trace[j][3]["for_"] == d["for_"] and trace[j][0] == t:
                e = trace[j][3]
                if e["cpu"] > 500:
                    cpu.append(f"{name(trace[j][2])} {e['cpu'] / 1000:.0f}K")
                if e["lost"] > 500:
                    lost.append(f"{name(trace[j][2])} {e['lost'] / 1000:.0f}K")
                j += 1
            if cpu:
                out.append((t, f"room for {name(d['for_'])}: evict {', '.join(cpu[:3])} (CPU copy kept)", "cpu"))
            if lost:
                out.append((t, f"room for {name(d['for_'])}: evict {', '.join(lost[:3])} (no CPU copy: lost)", "drop"))
            i = j
            continue
        if kind == "start":
            if d["older"]:
                out.append((t, f"EDF: {name(idx)} ahead of {len(d['older'])} that waited longer", "edf"))
            bits = []
            if d["cpu"] > 500:
                bits.append(f"reload {d['cpu'] / 1000:.0f}K from CPU")
            if d["recompute"] > 500:
                bits.append(f"recompute {d['recompute'] / 1000:.0f}K")
            if bits:
                out.append((t, f"{name(idx)} returns: {d['gpu'] / 1000:.0f}K still on GPU, " + ", ".join(bits),
                            "drop" if d["recompute"] > 500 else "cpu"))
        elif kind == "turn_done":
            out.append((t, f"{name(idx)} turn done " + ("LATE" if d["late"] else "on time"), "bad" if d["late"] else "ok"))
        i += 1
    return out


def blend(h, a):
    r, g, b = (int(h[i:i + 2], 16) for i in (1, 3, 5))
    return tuple(int(255 - a * (255 - c)) for c in (r, g, b))


def fixed_palette() -> Image.Image:
    rgb = lambda h: tuple(int(h[i:i + 2], 16) for i in (1, 3, 5))
    cols = [(255, 255, 255)] + [tuple(int(255 - (255 - 21) * k / 23) for _ in range(3)) for k in range(24)]
    for h in COLORS + [RED, "#dbe6fb"]:
        c = rgb(h)
        cols += [tuple(int(255 - a * (255 - x)) for x in c) for a in (0.15, 0.3, 0.45, 0.6, 0.8, 1.0)]
        cols += [tuple(int(x * a + 21 * (1 - a)) for x in c) for a in (0.4, 0.7)]
    cols = list(dict.fromkeys(cols))[:256]
    img = Image.new("P", (1, 1))
    img.putpalette([v for c in cols for v in c] + [0] * (768 - 3 * len(cols)))
    return img


def draw(f, util, log, name, color, sim, start, fonts):
    big, mid, small, bold = fonts
    cfg = sim.cfg
    im = Image.new("RGB", (W, H), BG)
    d = ImageDraw.Draw(im)
    d.rectangle([0, 0, W, 8], fill=INK)
    d.text((28, 20), "EDF on a real FreeInference day (simulated L40S, vLLM-validated step engine)", font=big, fill=INK)
    d.text((W - 28, 24), f"t = {(f['t'] - start) / 60:4.1f} min", font=bold, fill=INK, anchor="ra")

    x0, y0 = 28, 70                                    # ready queue
    d.text((x0, y0), f"Ready queue: {len(f['ready'])} waiting", font=bold, fill=INK)
    d.text((x0 + 365, y0 + 2), "earliest deadline first", font=small, fill=MUT, anchor="ra")
    for n, (idx, dl) in enumerate(f["ready"][:6]):
        y = y0 + 28 + n * 40
        left = dl - f["t"]
        d.rectangle([x0, y, x0 + 360, y + 33], outline=RED if n == 0 else RULE, width=3 if n == 0 else 1)
        d.rectangle([x0, y, x0 + 9, y + 33], fill=color(idx))
        d.text((x0 + 18, y + 8), f"{name(idx)}  call {sim.states[idx].i + 1}", font=mid, fill=INK)
        txt = ("past deadline" if left <= 0 else f"deadline in {left / 60:4.1f} min" if left < 7200
               else f"deadline in {left / 3600:4.1f} h")
        d.text((x0 + 350, y + 8), txt, font=mid, fill=RED if left < 60 else MUT, anchor="ra")
    if len(f["ready"]) > 6:
        d.text((x0, y0 + 28 + 6 * 40), f"+ {len(f['ready']) - 6} more", font=mid, fill=MUT)
    if not f["ready"]:
        d.text((x0, y0 + 34), "empty", font=mid, fill=MUT)

    gx, gy = 420, 70                                   # 8 running requests
    d.text((gx, gy), f"GPU: {len(f['runs'])} of {cfg.slots} requests running", font=bold, fill=INK)
    for j in range(cfg.slots):
        x, y = gx + (j % 4) * 190, gy + 28 + (j // 4) * 78
        d.rectangle([x, y, x + 180, y + 70], outline=INK, width=2)
        if j >= len(f["runs"]):
            d.text((x + 90, y + 26), "free", font=mid, fill=MUT, anchor="ma")
            continue
        idx, phase, pre = sorted(f["runs"])[j]
        d.rectangle([x + 2, y + 2, x + 178, y + 68], fill=color(idx))
        d.text((x + 90, y + 8), name(idx), font=bold, fill="white", anchor="ma")
        d.text((x + 90, y + 32), phase, font=small, fill="white", anchor="ma")
        if phase == "computing prompt":
            d.text((x + 90, y + 49), f"{pre / 1000:.0f}K tokens to go", font=small, fill="white", anchor="ma")

    ux, uy, uw = 420, 252, 752                         # utilization
    d.text((ux, uy), "GPU utilization (requests running, of 8)", font=bold, fill=INK)
    top, bot = uy + 28, uy + 100
    d.line([ux, bot, ux + uw, bot], fill=RULE)
    d.line([ux, top, ux + uw, top], fill=RULE)
    d.text((ux - 8, top), "100%", font=small, fill=MUT, anchor="rm")
    d.text((ux - 8, bot), "0%", font=small, fill=MUT, anchor="rm")
    if len(util) > 1:
        n = len(util)
        pts = [(ux + uw * k / max(1, n - 1) * n / FRAMES[0], bot - (bot - top) * v) for k, v in enumerate(util)]
        d.polygon(pts + [(pts[-1][0], bot), (ux, bot)], fill="#dbe6fb")
        d.line(pts, fill="#2f6fdf", width=3)

    mx, my = 28, 400                                   # memory
    pool, cpu_cap = cfg.kv_tokens, cfg.cpu_tokens
    d.text((mx, my), f"GPU KV pool ({pool / 1000:.0f}K tokens)", font=bold, fill=INK)
    d.text((mx + 640, my), f"CPU tier ({cpu_cap / 1e6:.2f}M tokens)", font=bold, fill=INK)
    bw, by, cx, cw = 600, my + 28, mx + 640, 504
    d.rectangle([mx, by, mx + bw, by + 40], outline=INK, width=2)
    d.rectangle([cx, by, cx + cw, by + 40], outline=INK, width=2)
    pos = mx
    for idx, tok in sorted(f["gpu"].items(), key=lambda kv: (kv[0] not in f["running"], kv[0])):
        w = bw * tok / pool
        run = idx in f["running"]
        d.rectangle([pos, by + 2, pos + w, by + 38], fill=color(idx) if run else blend(color(idx), 0.45))
        if w > 44:
            d.text((pos + w / 2, by + 12), name(idx), font=small, fill="white" if run else INK, anchor="ma")
        pos += w
    pos = cx
    for idx, tok in sorted(f["cpu"].items()):
        w = cw * tok / cpu_cap
        d.rectangle([pos, by + 2, pos + w, by + 38], fill=blend(color(idx), 0.45))
        if w > 44:
            d.text((pos + w / 2, by + 12), name(idx), font=small, fill=INK, anchor="ma")
        pos += w
    used = sum(f["gpu"].values())
    d.text((mx, by + 48), f"{used / pool:.0%} full   solid: running   pale: idle, its tools are running", font=small, fill=MUT)
    d.text((cx, by + 48), "copies of finished calls' caches; oldest shrink when full", font=small, fill=MUT)

    lx, ly = 28, 520                                   # decisions
    d.text((lx, ly), "Scheduler decisions (the simulator's own log)", font=bold, fill=INK)
    recent = [m for m in log if m[0] <= f["t"]][-6:]
    for n, (t, msg, kind) in enumerate(reversed(recent)):
        d.text((lx, ly + 26 + n * 21), f"{(t - start) / 60:4.1f} min  {msg}", font=mid, fill=TONE[kind])
    return im


FRAMES = [0]


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("out")
    ap.add_argument("--day", default="2026-08-26")
    ap.add_argument("--load", type=float, default=0.9)
    ap.add_argument("--scale", type=float, default=4.0)
    ap.add_argument("--minutes", type=float, default=12.0)
    ap.add_argument("--every", type=float, default=4.0, help="simulated seconds per frame")
    ap.add_argument("--ms", type=int, default=150, help="display time per frame")
    args = ap.parse_args()
    sessions, cfg, cheap = build(args.day, args.load, args.scale)
    start = busiest_window(sessions, cfg, cheap, args.minutes)
    frames, trace, sim = record(sessions, cfg, cheap, start, args.minutes, args.every)
    FRAMES[0] = len(frames)
    order = {}
    for f in frames:
        for idx in list(f["gpu"]) + [x[0] for x in f["ready"]] + [r[0] for r in f["runs"]]:
            order.setdefault(idx, len(order))
    name = lambda idx: f"S{order.setdefault(idx, len(order)) + 1}"
    color = lambda idx: COLORS[order.setdefault(idx, len(order)) % len(COLORS)]
    log = messages(trace, name)
    fonts = (ImageFont.truetype(BOLD, 21), ImageFont.truetype(FONT, 15), ImageFont.truetype(FONT, 12),
             ImageFont.truetype(BOLD, 16))
    util, ims = [], []
    for f in frames:
        util.append(len(f["runs"]) / cfg.slots)
        ims.append(draw(f, util, log, name, color, sim, start, fonts))
    if args.out.endswith(".mp4"):
        import sys
        sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parent))
        from write_video import write_mp4
        write_mp4(ims, args.out, args.ms)
    else:
        pal = [im.quantize(palette=fixed_palette(), dither=Image.Dither.NONE) for im in ims]
        pal[0].save(args.out, save_all=True, append_images=pal[1:], duration=args.ms, loop=0)
    kinds = {}
    for _, _, k in log:
        kinds[k] = kinds.get(k, 0) + 1
    print(f"{args.out}: {len(ims)} frames, window from {start / 60:.0f} min, {len(order)} sessions, decisions {kinds}")


if __name__ == "__main__":
    main()
