"""Reduce the SemiAnalysis Claude Code traces (WekaTrace format, HF semianalysisai/cc-traces-weka-062126,
Apache-2.0) to the replay's session format, the one extract.py writes for FreeInference.

    python -m analysis.replay.extract_semianalysis data/semianalysis/raw/traces.jsonl data/semianalysis

What the trace gives and how it maps:
  - per request: `t` (s since the session's start), `in` (64-token KV blocks x 64), `out`, `hash_ids` (the
    blocks; comparable within a session only), `api_time` (the call's duration, s).
  - the prefix shared with the previous request of the same stream: their common leading hash_ids x 64.
  - gap = next request's t - (t + api_time). Sessions carry no user-turn marks, so a gap over --user-gap-s is
    taken as the user's reply (the replay can then replace it, e.g. a fixed 5 s); shorter ones are tool rounds.
  - each sub-agent group becomes its own session, starting when the main agent launched it; the main stream's
    wait for it stays a recorded gap (cat "subagent"). In the replay the two then run independently.
  - sessions have no absolute start times: they are placed as a Poisson process over --span-h hours (seed 0),
    and the sweeps' compression and burst options set the load and burstiness from there.

Sessions are split by a hash of their id: --train-share of them (with their sub-agents) go to OUT/train for the
history tables, the rest to OUT/compact. Both files are named synth__DAY.json (DAY is --day, a label).
"""

from __future__ import annotations

import argparse
import json
import os
import random
import zlib
from collections import Counter

import orjson

BLOCK = 64


def _lcp(a: list, b: list) -> int:
    n = 0
    for x, y in zip(a, b):
        if x != y:
            break
        n += 1
    return n


def stream(reqs: list[dict], start_ms: float, sid: str, user_gap_s: float, stats: Counter) -> dict | None:
    """One request stream (the main agent's or a sub-agent's) as a session record. Sub-agent entries in
    the main stream are skipped: the main agent's next request comes after them anyway."""
    calls = [r for r in reqs if r.get("type") != "subagent" and r.get("in") is not None]
    if not calls:
        return None
    t0 = calls[0]["t"]
    out, prev = [], None
    for i, r in enumerate(calls):
        nxt = calls[i + 1] if i + 1 < len(calls) else None
        end = r["t"] + (r.get("api_time") or 0.0)
        gap = None if nxt is None else max(0.0, nxt["t"] - end)
        sub_between = nxt is not None and any(x.get("type") == "subagent" and r["t"] <= x["t"] < nxt["t"] for x in reqs)
        lcp = _lcp(prev["hash_ids"], r["hash_ids"]) * BLOCK if prev is not None else 0
        out.append({"start": start_ms + 1000 * (r["t"] - t0), "end": start_ms + 1000 * (end - t0),
                    "prompt": r["in"], "lcp": min(lcp, r["in"]), "completion": r.get("out") or 0,
                    "user": i == 0, "append": False, "model": r.get("model"),
                    "cat": "__none__" if gap is None else ("subagent" if sub_between else "tool"),
                    "gap": None if gap is None else 1000 * gap})
        prev = r
    for i in range(1, len(out)):                     # a long pause before a request: the user's turn
        if out[i - 1]["gap"] is not None and out[i - 1]["gap"] > 1000 * user_gap_s:
            out[i]["user"] = True
            out[i - 1]["cat"] = "__none__"
            stats["user_turns_inferred"] += 1
    stats["requests"] += len(out)
    stats["prompt_tokens"] += sum(x["prompt"] for x in out)
    stats["lcp_tokens"] += sum(x["lcp"] for x in out)
    return {"sid": sid, "user": None, "harness": "claude-code", "start": out[0]["start"], "requests": out}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("traces", help="traces.jsonl")
    ap.add_argument("out", help="writes OUT/compact and OUT/train")
    ap.add_argument("--day", default="2026-06-21", help="a label for the files (the snapshot's date)")
    ap.add_argument("--span-h", type=float, default=24.0, help="session starts spread over this many hours")
    ap.add_argument("--user-gap-s", type=float, default=60.0, help="a longer gap is taken as the user's reply")
    ap.add_argument("--train-share", type=float, default=0.3)
    args = ap.parse_args()
    rng, stats = random.Random(0), Counter()
    kept, train, t = [], [], 0.0
    rate = None
    with open(args.traces, "rb") as fh:
        lines = fh.readlines()
    rate = len(lines) / (args.span_h * 3600)
    for line in lines:
        s = orjson.loads(line)
        t += rng.expovariate(rate)
        start = 1000 * t
        dest = train if zlib.crc32(s["id"].encode()) / 2**32 < args.train_share else kept
        main_rec = stream(s["requests"], start, s["id"], args.user_gap_s, stats)
        if main_rec is None:
            continue
        dest.append(main_rec)
        stats["sessions"] += 1
        t_first = next(r["t"] for r in s["requests"] if r.get("type") != "subagent")
        for g in (r for r in s["requests"] if r.get("type") == "subagent"):
            sub = stream(g.get("requests") or [], start + 1000 * (g["t"] - t_first),
                         f'{s["id"]}/{g.get("agent_id")}', args.user_gap_s, stats)
            if sub is not None:
                dest.append(sub)
                stats["subagent_sessions"] += 1
    for sub, sessions in (("compact", kept), ("train", train)):
        os.makedirs(os.path.join(args.out, sub), exist_ok=True)
        st = dict(stats, sessions_in_file=len(sessions))
        with open(os.path.join(args.out, sub, f"synth__{args.day}.json"), "wb") as fh:
            fh.write(orjson.dumps({"stats": st, "sessions": sessions}))
    print(json.dumps(dict(stats, kept=len(kept), train=len(train))), flush=True)


if __name__ == "__main__":
    main()
