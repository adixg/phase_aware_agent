"""Reduce a day of the GitHub Copilot Coding Agent Traces 2026 (Azure, CC-BY; arXiv 2608.00101) to the
replay's session format, the one extract.py writes for FreeInference, so run_gate.load and the sweeps read it.

    python -m analysis.replay.extract_copilot data/copilot/raw/date=2026-06-02 data/copilot --sample 0.02

What maps to what (the release has token counts and timings, no text and no block hashes):
  - a session's LLM calls over all its turns, in time order. A call's `timestamp` is when it ended (the tool
    batch it triggers starts right after), so start = timestamp - duration_ms.
  - prompt / completion tokens as recorded. The prefix shared with the previous call is the provider's cached
    count, capped at the previous prompt + completion (a cache hit from elsewhere, such as a shared system
    prompt, is not counted for the first call).
  - user = the call was user-initiated (initiator_type "user"), the start of a user turn.
  - gap = next call's start - this call's end; cat = the slowest tool of the batches started in that gap.

Sessions are sampled by a hash of their id, as a load balancer might send a share of them to one server:
--sample 0.02 keeps about 2%, and --train-sample writes a disjoint share to OUT/train (history tables for the
schedulers that need them). Output: OUT/compact/s{pct}__DAY.json and OUT/train/s{pct}__DAY.json.
"""

from __future__ import annotations

import argparse
import datetime
import glob
import gzip
import json
import os
import zlib
from collections import Counter

import orjson


def _ms(ts: str) -> float:
    """'2026-06-02T13:34:20.500000000Z' -> ms since the epoch (nanoseconds cut to microseconds)."""
    day, _, rest = ts.rstrip("Z").partition("T")
    hms, _, frac = rest.partition(".")
    t = datetime.datetime.fromisoformat(f"{day}T{hms}+00:00").timestamp() * 1000
    return t + (int((frac + "000")[:3]) if frac else 0)


def session_record(s: dict, stats: Counter) -> dict | None:
    calls, tools = [], []
    for t in s["turns"]:
        for c in t["llm_calls"]:
            end = _ms(c["timestamp"])
            calls.append((end - (c["duration_ms"] or 0.0), end, c))
        for b in t["tool_batches"]:
            start = _ms(b["timestamp"])
            slow = max(b["function_calls"], key=lambda f: f.get("duration_ms") or 0.0, default=None)
            tools.append((start, slow["name"] if slow else "Other", len(b["function_calls"])))
    if not calls:
        return None
    calls.sort(key=lambda x: x[0])
    tools.sort()
    out, j = [], 0
    for i, (start, end, c) in enumerate(calls):
        tok = c["tokens"] or {}
        prompt, completion, cached = tok.get("prompt") or 0, tok.get("completion") or 0, tok.get("cached") or 0
        nxt = calls[i + 1][0] if i + 1 < len(calls) else None
        cat, n_tools, slowest = "__none__", 0, -1.0
        while j < len(tools) and (nxt is None or tools[j][0] < nxt):
            if tools[j][0] >= start:      # a batch belongs to the gap after the call that preceded it
                n_tools += tools[j][2]
                cat = tools[j][1] if cat == "__none__" else cat
            j += 1
        if i:
            prev = out[-1]
            lcp = min(cached, prompt, prev["prompt"] + prev["completion"])
        else:
            lcp = 0
            stats["first_call_cached_tokens"] += cached
        stats["overlapping_calls"] += nxt is not None and nxt < end
        out.append({"start": start, "end": end, "prompt": prompt, "lcp": lcp, "completion": completion,
                    "cached": cached, "user": c.get("initiator_type") == "user", "append": False,
                    "cat": cat, "n_tools": n_tools, "model": c.get("model"),
                    "gap": None if nxt is None else max(0.0, nxt - end)})
    out[0]["user"] = True
    stats["prompt_tokens"] += sum(r["prompt"] for r in out)
    stats["lcp_tokens"] += sum(r["lcp"] for r in out)
    stats["cached_tokens"] += sum(r["cached"] for r in out)
    return {"sid": s["session_id"], "user": None, "harness": "copilot", "start": out[0]["start"], "requests": out}


def bucket(sid: str) -> float:
    return zlib.crc32(sid.encode()) / 2**32


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("day_dir", help="an extracted release day, e.g. data/copilot/raw/date=2026-06-02")
    ap.add_argument("out", help="writes OUT/compact and OUT/train")
    ap.add_argument("--sample", type=float, default=0.02, help="share of sessions kept for the replay")
    ap.add_argument("--train-sample", type=float, default=0.02, help="a disjoint share for history tables")
    args = ap.parse_args()
    if args.sample + args.train_sample > 1:
        ap.error("--sample + --train-sample must be at most 1")
    day = os.path.basename(args.day_dir.rstrip("/")).removeprefix("date=")
    day_start = _ms(f"{day}T00:00:00Z")
    stats, kept, train = Counter(), [], []
    for path in sorted(glob.glob(os.path.join(args.day_dir, "*.jsonl.gz"))):
        with gzip.open(path, "rb") as fh:
            for line in fh:
                s = orjson.loads(line)
                stats["sessions_in_day"] += 1
                b = bucket(s["session_id"])
                dest = kept if b < args.sample else train if b < args.sample + args.train_sample else None
                if dest is None:
                    continue
                rec = session_record(s, stats)
                if rec is not None and rec["start"] < day_start:
                    stats["started_the_day_before"] += 1     # would stretch the day's timeline
                elif rec is not None:
                    dest.append(rec)
    pct = f"{100 * args.sample:g}pct"
    for sub, sessions in (("compact", kept), ("train", train)):
        os.makedirs(os.path.join(args.out, sub), exist_ok=True)
        st = dict(stats, sessions=len(sessions), requests=sum(len(s["requests"]) for s in sessions))
        with open(os.path.join(args.out, sub, f"{pct}__{day}.json"), "wb") as fh:
            fh.write(orjson.dumps({"stats": st, "sessions": sessions}))
    print(day, json.dumps(dict(stats, kept=len(kept), train=len(train))), flush=True)


if __name__ == "__main__":
    main()
