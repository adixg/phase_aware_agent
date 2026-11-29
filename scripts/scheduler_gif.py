"""An animated GIF of the scheduler's rules on a toy workload: eight agent sessions in two bursts on one GPU with 3 slots, a 130K-token
KV pool and a 50K-token CPU tier. The toy follows the replay simulator's rules:

  1. ready calls are ordered by their session's deadline (EDF)
  2. the first call starts when a slot is free and its cache fits; otherwise it waits at the head of the line
  3. to make room, the least recently used idle session's prefix is evicted: copied to the CPU tier if it has room,
     else dropped
  4. a returning call reuses its prefix still on the GPU for free, reloads what the CPU tier holds (fast), and
     recomputes the rest (slow)
  5. running calls are never preempted

Costs are illustrative (prefill 10K tokens/s, CPU reload 60K tokens/s, 0.6 s to write an answer), not fitted.

    ~/.venvs/viz/bin/python scripts/scheduler_gif.py OUT.gif
"""

from __future__ import annotations

import sys

from PIL import Image, ImageDraw, ImageFont

POOL, CPU, SLOTS = 130.0, 50.0, 3              # thousands of tokens; slots
PREFILL, RELOAD, DECODE = 6.0, 60.0, 1.2      # K tokens/s, K tokens/s, s per answer
DT, T_END, FRAME_EVERY = 0.05, 40.0, 0.25      # simulated seconds
W, H = 1120, 640
FONT = "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"
BOLD = "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"
COLORS = ["#2f6fdf", "#e4572e", "#29a35a", "#9b51e0", "#d4a017", "#17a2b8", "#c2185b", "#5d6d7e"]
INK, MUT, RULE, BG, RED = "#151515", "#666666", "#d6d6d6", "#ffffff", "#e4002b"

# (name, arrival s, [(new prompt tokens K, tool time after s or None at the end)])
SESSIONS = [                                   # two bursts; the second brings short sessions with near deadlines
    ("S1", 0.0, [(24, 6.0), (4, 5.0), (5, 9.0), (4, None)]),
    ("S2", 0.3, [(30, 9.0), (5, 4.0), (6, None)]),
    ("S3", 0.6, [(18, 10.0), (4, 3.0), (5, None)]),
    ("S4", 0.9, [(28, 5.0), (6, 7.0), (5, None)]),
    ("S5", 1.2, [(20, 8.0), (5, 6.0), (4, None)]),
    ("S6", 12.0, [(10, 2.0), (3, None)]),
    ("S7", 12.3, [(8, 3.0), (3, None)]),
    ("S8", 12.6, [(26, 6.0), (5, 4.0), (4, None)]),
]


class S:
    def __init__(self, i, name, arrival, calls):
        self.i, self.name, self.arrival, self.calls = i, name, arrival, calls
        self.k, self.prefix = 0, 0.0          # next call; tokens its prompt shares with the cached history
        self.gpu = self.cpu = 0.0             # cached tokens on the GPU / in the CPU tier
        self.state, self.ready_at, self.idle_since = "new", arrival, 0.0
        alone = sum(new / PREFILL + DECODE for new, _ in calls) + sum(g for _, g in calls if g)
        self.deadline = arrival + 1.6 * alone
        self.phase, self.left, self.done_at = None, 0.0, None


def run():
    ss = [S(i, *x) for i, x in enumerate(SESSIONS)]
    slots, log, frames, util = [None] * SLOTS, [], [], []
    waiting = [None]                              # the call last logged as waiting for memory
    t, next_frame = 0.0, 0.0

    def used():
        return sum(s.gpu for s in ss)

    def emit(msg, kind="info"):
        log.append((t, msg, kind))

    while t <= T_END + 1e-9:
        for s in ss:                              # arrivals and returns from tools
            if s.state in ("new", "tool") and t >= s.ready_at - 1e-9:
                s.state = "ready"
        # running calls advance: reload -> prefill -> decode
        for j, s in enumerate(slots):
            if s is None:
                continue
            s.left -= DT
            while s.left <= 1e-9:
                if s.phase == "reload":
                    s.phase, s.left = "prefill", s.left + s.pre_s
                elif s.phase == "prefill":
                    s.phase, s.left = "decode", s.left + DECODE
                else:
                    new, gap = s.calls[s.k]
                    s.prefix += new + 2.0                     # its prompt and answer stay cached
                    s.gpu = s.prefix
                    s.k += 1
                    slots[j] = None
                    if gap is None:
                        s.state, s.done_at = "done", t
                        s.gpu = 0.0
                        emit(f"{s.name} finished " + ("on time" if t <= s.deadline else "LATE"), "ok" if t <= s.deadline else "bad")
                    else:
                        s.state, s.ready_at, s.idle_since = "tool", t + gap, t
                    break
        # dispatch in deadline order (rules 1-4)
        while None in slots:
            ready = sorted((s for s in ss if s.state == "ready"), key=lambda s: s.deadline)
            if not ready:
                break
            h = ready[0]
            older = [s for s in ready[1:] if s.ready_at < h.ready_at - 1e-9]
            if older:                                     # rule 1 in action: a later arrival goes first
                o = min(older, key=lambda s: s.ready_at)
                emit(f"EDF: {h.name} before {o.name}, deadline {o.deadline - h.deadline:.0f} s sooner", "edf")
            new = h.calls[h.k][0]
            need = h.prefix + new + 2.0 - h.gpu           # room for the rest of its prompt and its answer
            free = POOL - used()
            idle = sorted((s for s in ss if s.state == "tool" and s.gpu > 0), key=lambda s: s.idle_since)
            if need > free + sum(s.gpu for s in idle):
                if waiting[0] != (h.name, h.k):
                    emit(f"{h.name} waits: no room for its cache", "wait")
                    waiting[0] = (h.name, h.k)
                break
            moved_parts, dropped_parts = [], []
            for v in idle:                                # rule 3: least recently used idle prefix first
                if need <= POOL - used():
                    break
                take = min(v.gpu, need - (POOL - used()))
                v.gpu -= take
                room = CPU - sum(s.cpu for s in ss)
                moved = min(take, max(0.0, room))
                v.cpu += moved
                if moved > 0.5:
                    moved_parts.append(f"{v.name} {moved:.0f}K")
                if take - moved > 0.5:
                    dropped_parts.append(f"{v.name} {take - moved:.0f}K")
            if moved_parts:
                emit(f"room for {h.name}: evict " + ", ".join(moved_parts) + " to CPU tier", "cpu")
            if dropped_parts:
                emit(f"room for {h.name}: drop " + ", ".join(dropped_parts) + " (CPU tier full)", "drop")
            reuse_gpu = min(h.gpu, h.prefix)
            reuse_cpu = min(h.cpu, h.prefix - reuse_gpu)
            recompute = h.prefix - reuse_gpu - reuse_cpu
            h.cpu -= reuse_cpu
            h.gpu = h.prefix + new + 2.0                  # reserved while it runs
            if h.k > 0:
                parts = []
                if reuse_cpu > 0.5:
                    parts.append(f"reload {reuse_cpu:.0f}K from CPU")
                if recompute > 0.5:
                    parts.append(f"recompute {recompute:.0f}K")
                if parts:
                    emit(f"{h.name} returns: " + ", ".join(parts), "drop" if recompute > 0.5 else "cpu")
            else:
                emit(f"{h.name} starts (deadline {h.deadline:.0f} s)")
            h.pre_s = (new + recompute) / PREFILL
            h.reload_k, h.recompute_k = reuse_cpu, recompute
            h.phase, h.left = ("reload", reuse_cpu / RELOAD) if reuse_cpu > 0.5 else ("prefill", h.pre_s)
            h.state = "running"
            slots[slots.index(None)] = h
        if t >= next_frame - 1e-9:
            util.append(sum(s is not None for s in slots) / SLOTS)
            frames.append(snapshot(t, ss, slots, log, util))
            next_frame += FRAME_EVERY
        t += DT
    return frames


def snapshot(t, ss, slots, log, util):
    return {"t": t, "util": list(util), "log": list(log[-6:]),
            "slots": [None if s is None else (s.i, s.name, s.phase, s.k, getattr(s, "reload_k", 0), getattr(s, "recompute_k", 0)) for s in slots],
            "sessions": [(s.i, s.name, s.state, s.gpu, s.cpu, s.deadline, s.k, len(s.calls), s.ready_at, s.done_at) for s in ss]}


def draw(f, fonts):
    big, mid, small, bold = fonts
    im = Image.new("RGB", (W, H), BG)
    d = ImageDraw.Draw(im)
    d.rectangle([0, 0, W, 8], fill=INK)
    d.text((28, 22), "EDF scheduler: deadline order, LRU eviction, CPU tier", font=big, fill=INK)
    d.text((W - 28, 26), f"t = {f['t']:4.1f} s", font=bold, fill=INK, anchor="ra")

    # ready queue
    x0, y0 = 28, 78
    d.text((x0, y0), "Ready queue (earliest deadline first)", font=bold, fill=INK)
    ready = sorted((s for s in f["sessions"] if s[2] == "ready"), key=lambda s: s[5])
    for n, s in enumerate(ready[:5]):
        y = y0 + 30 + n * 46
        left = s[5] - f["t"]
        d.rectangle([x0, y, x0 + 330, y + 38], outline=RED if n == 0 else RULE, width=3 if n == 0 else 1)
        d.rectangle([x0, y, x0 + 10, y + 38], fill=COLORS[s[0]])
        d.text((x0 + 20, y + 9), f"{s[1]}  call {s[6] + 1}/{s[7]}", font=mid, fill=INK)
        d.text((x0 + 320, y + 9), f"deadline in {left:4.1f} s", font=mid, fill=RED if left < 6 else MUT, anchor="ra")
    if not ready:
        d.text((x0, y0 + 40), "empty", font=mid, fill=MUT)

    # GPU slots
    gx, gy = 400, 78
    d.text((gx, gy), f"GPU: {SLOTS} slots", font=bold, fill=INK)
    phase_name = {"reload": "reloading cache", "prefill": "computing prompt", "decode": "writing answer"}
    for j, s in enumerate(f["slots"]):
        x = gx + j * 172
        d.rectangle([x, gy + 30, x + 160, gy + 120], outline=INK, width=2)
        if s is None:
            d.text((x + 80, gy + 66), "free", font=mid, fill=MUT, anchor="ma")
            continue
        i, name, phase, k, rk, ck = s
        d.rectangle([x + 2, gy + 32, x + 158, gy + 118], fill=COLORS[i])
        d.text((x + 80, gy + 44), name, font=big, fill="white", anchor="ma")
        d.text((x + 80, gy + 86), phase_name[phase], font=small, fill="white", anchor="ma")
        if phase == "prefill" and ck > 0.5:
            d.text((x + 80, gy + 102), f"(incl. {ck:.0f}K recompute)", font=small, fill="white", anchor="ma")

    # utilization over time
    ux, uy, uw, uh = 400, 230, 672, 120
    d.text((ux, uy), "GPU utilization (slots in use)", font=bold, fill=INK)
    top, bot = uy + 28, uy + 28 + uh - 30
    d.line([ux, bot, ux + uw, bot], fill=RULE)
    d.line([ux, top, ux + uw, top], fill=RULE)
    d.text((ux - 8, top), "100%", font=small, fill=MUT, anchor="rm")
    d.text((ux - 8, bot), "0%", font=small, fill=MUT, anchor="rm")
    u = f["util"][-160:]
    if len(u) > 1:
        pts = [(ux + uw * n / 159, bot - (bot - top) * v) for n, v in enumerate(u)]
        d.polygon(pts + [(pts[-1][0], bot), (ux, bot)], fill="#dbe6fb")
        d.line(pts, fill="#2f6fdf", width=3)

    # memory: KV pool and CPU tier
    mx, my = 28, 380
    d.text((mx, my), f"GPU KV pool ({POOL:.0f}K tokens)", font=bold, fill=INK)
    d.text((mx + 560, my), f"CPU tier ({CPU:.0f}K)", font=bold, fill=INK)
    bw, by = 520, my + 30
    d.rectangle([mx, by, mx + bw, by + 40], outline=INK, width=2)
    cx, cw = mx + 560, 260
    d.rectangle([cx, by, cx + cw, by + 40], outline=INK, width=2)
    pos, cpos = mx, cx
    for s in sorted(f["sessions"], key=lambda s: s[0]):
        i, name, state, gpu, cpu = s[:5]
        if gpu > 0.05:
            w = bw * gpu / POOL
            fill = COLORS[i] if state == "running" else blend(COLORS[i], 0.45)
            d.rectangle([pos, by + 2, pos + w, by + 38], fill=fill)
            if w > 34:
                d.text((pos + w / 2, by + 12), name, font=small, fill="white" if state == "running" else INK, anchor="ma")
            pos += w
        if cpu > 0.05:
            w = cw * cpu / CPU
            d.rectangle([cpos, by + 2, cpos + w, by + 38], fill=blend(COLORS[i], 0.45))
            if w > 34:
                d.text((cpos + w / 2, by + 12), name, font=small, fill=INK, anchor="ma")
            cpos += w
    d.text((mx, by + 50), "solid: running   pale: idle, its tools are running", font=small, fill=MUT)

    # decisions
    lx, ly = 28, 500
    d.text((lx, ly), "Scheduler decisions", font=bold, fill=INK)
    tone = {"cpu": "#2f6fdf", "drop": RED, "wait": "#b8860b", "ok": "#29a35a", "bad": RED, "info": INK, "edf": "#9b51e0"}
    for n, (when, msg, kind) in enumerate(reversed(f["log"][-5:])):
        d.text((lx, ly + 28 + n * 21), f"{when:5.1f} s  {msg}", font=mid, fill=tone[kind])

    # session status, right
    sx, sy = 640, 500
    d.text((sx, sy), "Sessions", font=bold, fill=INK)
    label = {"new": "not arrived", "ready": "waiting", "running": "on GPU", "tool": "tools running", "done": "done"}
    for n, s in enumerate(f["sessions"]):
        y = sy + 28 + (n % 4) * 21
        x = sx + (n // 4) * 220
        d.rectangle([x, y + 3, x + 12, y + 15], fill=COLORS[s[0]])
        st = label[s[2]]
        if s[2] == "done":
            st = "on time" if s[9] <= s[5] else "late"
        d.text((x + 18, y), f"{s[1]}: {st}", font=mid, fill=INK)
    return im


def blend(hex_color, alpha):
    r, g, b = (int(hex_color[i:i + 2], 16) for i in (1, 3, 5))
    return tuple(int(255 - alpha * (255 - c)) for c in (r, g, b))


def fixed_palette() -> Image.Image:
    """One palette for every frame (per-frame palettes shift colours between frames): each session colour with ramps
    to white (pale fills, anti-aliased white text) and to the ink, a grey ramp, and the page's other colours."""
    rgb = lambda h: tuple(int(h[i:i + 2], 16) for i in (1, 3, 5))
    cols = [(255, 255, 255)] + [tuple(int(255 - (255 - 21) * k / 23) for _ in range(3)) for k in range(24)]
    for h in COLORS + [RED, "#dbe6fb", "#b8860b"]:
        c = rgb(h)
        cols += [tuple(int(255 - a * (255 - x)) for x in c) for a in (0.15, 0.3, 0.45, 0.6, 0.75, 0.9, 1.0)]
        cols += [tuple(int(x * a + 21 * (1 - a)) for x in c) for a in (0.25, 0.5, 0.75)]
    cols = list(dict.fromkeys(cols))[:256]
    img = Image.new("P", (1, 1))
    img.putpalette([v for c in cols for v in c] + [0] * (768 - 3 * len(cols)))
    return img


def main():
    out = sys.argv[1] if len(sys.argv) > 1 else "scheduler.gif"
    fonts = (ImageFont.truetype(BOLD, 24), ImageFont.truetype(FONT, 16), ImageFont.truetype(FONT, 13),
             ImageFont.truetype(BOLD, 17))
    frames = [draw(f, fonts) for f in run()]
    if out.endswith(".mp4"):
        from write_video import write_mp4
        write_mp4(frames, out, 150)
    else:
        pal = [im.quantize(palette=fixed_palette(), dither=Image.Dither.NONE) for im in frames]
        pal[0].save(out, save_all=True, append_images=pal[1:], duration=150, loop=0, optimize=False)
    print(out, len(frames), "frames")


if __name__ == "__main__":
    main()
