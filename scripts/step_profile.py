"""Measure vLLM's step time against what is in the step, to fit the replay simulator's step-cost model
(analysis/replay/sim.py, engine "steps"): step = a + b x prefill tokens + c x decoding requests + d x KV tokens read.

Every request is random token IDs (no prefix reuse) with a forced output length; each streamed chunk's arrival
is timed, so the gaps between a request's chunks are the server's steps. Three experiments:

    decode   n requests decoding together at context L (all prompts sent at once; timed once all are decoding)
    prefill  one prompt of P tokens alone: its time to first token, and the server's own prefill, TTFT and
             queue times for it (from /metrics), which split the TTFT into GPU and off-GPU parts
    mixed    n requests decoding at context L while one prompt of P tokens is prefilled alongside them:
             the decoders' steps during it, and the prompt's own time to first token

    python scripts/step_profile.py --base-url http://localhost:PORT/v1 --out DIR [--smoke]

Writes DIR/step_profile.jsonl (one row per measurement) and DIR/server.json (the batching settings, from the
vLLM log given by --vllm-log). See scripts/step_profile.sbatch.
"""

from __future__ import annotations

import argparse
import json
import random
import re
import statistics as st
import sys
import threading
import time
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from pressure_replay import VOCAB, served_model  # noqa: E402

RNG = random.Random(0)


def fresh(n: int) -> list[int]:
    return [RNG.randrange(*VOCAB) for _ in range(n)]


def stream(base_url: str, model: str, prompt: list[int], n_out: int, out: dict, timeout: float = 1800) -> None:
    """One streamed completion; fills `out` with the send time, each chunk's arrival and the token counts."""
    body = {"model": model, "prompt": prompt, "max_tokens": n_out, "min_tokens": n_out, "ignore_eos": True,
            "temperature": 0.0, "stream": True, "stream_options": {"include_usage": True}}
    req = urllib.request.Request(base_url.rstrip("/") + "/completions", data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
    out["sent"], out["chunks"], usage = time.perf_counter(), [], {}
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        for line in resp:
            line = line.strip()
            if not line.startswith(b"data:") or line == b"data: [DONE]":
                continue
            chunk = json.loads(line[5:])
            if chunk.get("choices") and chunk["choices"][0].get("text") is not None:
                out["chunks"].append(time.perf_counter())
            if chunk.get("usage"):
                usage = chunk["usage"]
    out["end"] = time.perf_counter()
    out["prompt_tokens"], out["completion_tokens"] = usage.get("prompt_tokens"), usage.get("completion_tokens")


METRICS = {"engine_prefill": "vllm:request_prefill_time_seconds", "server_ttft": "vllm:time_to_first_token_seconds",
           "queue": "vllm:request_queue_time_seconds"}


def metric_sums(base_url: str) -> dict:
    """The server's own histogram sums (s) for METRICS, from /metrics; {} if it has none."""
    url = base_url.rstrip("/").removesuffix("/v1") + "/metrics"
    try:
        text = urllib.request.urlopen(url, timeout=30).read().decode()
    except OSError:
        return {}
    out = {}
    for key, name in METRICS.items():
        vals = [float(line.rsplit(" ", 1)[1]) for line in text.splitlines() if line.startswith(name + "_sum")]
        if vals:
            out[key] = sum(vals)
    return out


def run_together(base_url, model, jobs, stagger_s: float = 0.0):
    """Start (prompt, n_out) jobs in threads (with an optional delay before the last one); return their records."""
    outs, threads = [{} for _ in jobs], []
    for i, ((prompt, n_out), o) in enumerate(zip(jobs, outs)):
        if stagger_s and i == len(jobs) - 1:
            time.sleep(stagger_s)
        t = threading.Thread(target=stream, args=(base_url, model, prompt, n_out, o))
        t.start()
        threads.append(t)
    for t in threads:
        t.join()
    return outs


def gaps_in(o: dict, a: float, b: float) -> list[float]:
    c = o["chunks"]
    return [y - x for x, y in zip(c, c[1:]) if a <= x and y <= b]


def per_chunk_tokens(o: dict) -> float:
    """Tokens per streamed chunk after the first (normally 1; more if the server merges steps' outputs)."""
    return max(1.0, (o["completion_tokens"] - 1) / max(1, len(o["chunks"]) - 1))


def decode(args, model):
    for L in args.contexts:
        for n in args.batches:
            if n * (L + args.decode_tokens) > args.max_kv_tokens:
                continue
            outs = run_together(args.base_url, model, [(fresh(L), args.decode_tokens) for _ in range(n)])
            a = max(o["chunks"][0] for o in outs)            # all are decoding from here
            b = min(o["chunks"][-1] for o in outs)            # until the first one ends
            gaps = [g / per_chunk_tokens(o) for o in outs for g in gaps_in(o, a, b)]
            if len(gaps) < 5:
                continue
            yield {"exp": "decode", "n": n, "context": L, "kv_tokens": n * (L + args.decode_tokens / 2),
                   "prefill_tokens": 0, "step_ms": 1000 * st.median(gaps), "step_ms_mean": 1000 * st.mean(gaps),
                   "steps": len(gaps)}


def prefill(args, model):
    for P in args.prompts:
        for _ in range(2):
            m0 = metric_sums(args.base_url)
            (o,) = run_together(args.base_url, model, [(fresh(P), 1)])
            m1 = metric_sums(args.base_url)
            row = {"exp": "prefill", "n": 0, "context": 0, "prompt": P, "ttft_ms": 1000 * (o["chunks"][0] - o["sent"])}
            # the server's view of the same request: time in prefill on the engine (GPU), and its own TTFT and queue
            # time; the client's TTFT minus the engine's prefill is the off-GPU part (request handling, transfer)
            row.update({f"{k}_ms": 1000 * (m1[k] - m0[k]) for k in METRICS if k in m0 and k in m1})
            yield row


def mixed(args, model):
    L = args.mixed_context
    for n in args.mixed_batches:
        for P in args.prompts:
            jobs = [(fresh(L), args.mixed_decode_tokens) for _ in range(n)] + [(fresh(P), 1)]
            outs = run_together(args.base_url, model, jobs, stagger_s=args.stagger_s)
            dec, new = outs[:-1], outs[-1]
            a, b = new["sent"], new["chunks"][0]
            if any(o["chunks"][-1] < b for o in dec) or any(o["chunks"][0] > a for o in dec):
                print(f"mixed n={n} P={P}: decoders not all decoding through the prefill; skipped", flush=True)
                continue
            during = [g / per_chunk_tokens(o) for o in dec for g in gaps_in(o, a, b)]
            before = [g / per_chunk_tokens(o) for o in dec for g in gaps_in(o, max(o["chunks"][0] for o in dec), a)]
            yield {"exp": "mixed", "n": n, "context": L, "prompt": P, "ttft_ms": 1000 * (b - a),
                   "step_ms_during": 1000 * st.median(during) if during else None,
                   "step_ms_mean_during": 1000 * st.mean(during) if during else None,
                   "steps_during": len(during), "step_ms_before": 1000 * st.median(before) if before else None}


def server_settings(log_path: str | None) -> dict:
    """max_num_batched_tokens, chunked prefill and KV capacity, as the vLLM log states them."""
    if not log_path or not Path(log_path).exists():
        return {}
    text = Path(log_path).read_text(errors="replace")
    grab = lambda pat: (m.group(1) if (m := re.search(pat, text)) else None)
    return {"max_num_batched_tokens": grab(r"max_num_batched_tokens[=:\s'\"]+(\d+)"),
            "chunked_prefill": grab(r"(?:enable_chunked_prefill|chunked prefill)[=:\s'\"]+(\w+)"),
            "max_num_seqs": grab(r"max_num_seqs[=:\s'\"]+(\d+)"),
            "kv_cache_tokens": grab(r"GPU KV cache size:\s*([\d,]+)\s*tokens"),
            "vllm_version": grab(r"vLLM API server version\s*([\w.+-]+)")}


def main() -> None:
    ints = lambda s: [int(x) for x in s.split(",")]
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--base-url", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--vllm-log", default=None)
    ap.add_argument("--batches", type=ints, default=[1, 2, 4, 8, 16, 32])
    ap.add_argument("--contexts", type=ints, default=[512, 4096, 16384, 30000])
    ap.add_argument("--decode-tokens", type=int, default=128)
    ap.add_argument("--prompts", type=ints, default=[1024, 4096, 8192, 16384, 30000])
    ap.add_argument("--mixed-batches", type=ints, default=[1, 4, 8, 16])
    ap.add_argument("--mixed-context", type=int, default=2048)
    ap.add_argument("--mixed-decode-tokens", type=int, default=1024, help="long enough to outlast the prefill")
    ap.add_argument("--stagger-s", type=float, default=3.0, help="delay before the prompt: decoders get going")
    ap.add_argument("--max-kv-tokens", type=int, default=300_000, help="skip decode points needing more KV")
    ap.add_argument("--smoke", action="store_true", help="two points per experiment: a plumbing check")
    args = ap.parse_args()
    if args.smoke:
        args.batches, args.contexts, args.prompts, args.mixed_batches = [1, 4], [512], [1024], [2]
        args.decode_tokens, args.mixed_decode_tokens = 32, 256
    model = served_model(args.base_url)
    run_together(args.base_url, model, [(fresh(512), 8)])        # warm-up
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    json.dump(server_settings(args.vllm_log), open(out / "server.json", "w"), indent=1)
    with open(out / "step_profile.jsonl", "w") as f:
        for exp in (decode, prefill, mixed):
            for row in exp(args, model):
                f.write(json.dumps(row) + "\n")
                f.flush()
                print(json.dumps(row), flush=True)


if __name__ == "__main__":
    main()
