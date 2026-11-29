"""Fit the replay's step-cost model (sim.py Profile.step_*) to a scripts/step_profile.py run, and check it.

    python scripts/step_fit.py results/traces/stepprof-JOBID

step = a + b x prompt tokens in the step + c x decoding requests + d x thousands of KV tokens they read
       + e x (each prompt token x the KV tokens before it) / 1e6   (chunks attend to the prompt so far)
  - a, c, d: least squares on the decode experiment (n requests decoding at context L: steps of n tokens)
  - b and the per-request overhead o: least squares on the prefill experiment, TTFT(P) = o + sum over chunks (a + b chunk + e attention),
    T the server's chunk budget (max_num_batched_tokens)
  - check: the mixed experiment (n decoding while one prompt is prefilled): its TTFT against
    o + sum over its chunks of (a + b chunk + c n + d kv); then the prompt part's slowdown in mixed steps
    (step_mix) fitted to it as the median ratio
Also the slot engine's equivalent on the same GPU: decode_ms = the step at `--slots` decoding requests and a
typical context, prefill_ms = b, overhead_ms = o.
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("run", help="a stepprof-JOBID directory")
    ap.add_argument("--slots", type=int, default=8, help="for the slot-engine equivalent")
    ap.add_argument("--chunk-tokens", type=int, default=None, help="the server's chunk budget, if its log omits it")
    ap.add_argument("--context", type=float, default=16000, help="typical context, for the slot-engine equivalent")
    args = ap.parse_args()
    d = Path(args.run)
    rows = [json.loads(line) for line in open(d / "step_profile.jsonl")]
    server = json.load(open(d / "server.json"))
    if args.chunk_tokens:
        T = args.chunk_tokens
    elif server.get("max_num_batched_tokens"):
        T = int(server["max_num_batched_tokens"])
    else:
        raise SystemExit("the vLLM log states no max_num_batched_tokens: pass --chunk-tokens (vLLM 0.31's server default "
                         "is 8192 on GPUs of 70 GB or more, else 2048)")

    dec = [r for r in rows if r["exp"] == "decode"]
    X = np.array([[1, r["n"], r["kv_tokens"] / 1000] for r in dec])
    y = np.array([r["step_ms"] for r in dec])
    (a, c, kv), *_ = np.linalg.lstsq(X, y, rcond=None)
    pred = X @ np.array([a, c, kv])
    print(f"decode: {len(dec)} points, step = {a:.2f} + {c:.3f} n + {kv:.4f} kv/1000 ms; "
          f"error median {np.median(np.abs(pred / y - 1)):.0%}, max {np.max(np.abs(pred / y - 1)):.0%}")
    for r, p in zip(dec, pred):
        print(f"   n {r['n']:2d}  context {r['context']:6d}   measured {r['step_ms']:6.2f}   model {p:6.2f}")

    def chunks(P, n):            # (chunk, KV tokens before it) for a P-token prompt beside n decoding requests
        out, done = [], 0
        while done < P:
            g = min(P - done, T - n)
            out.append((g, done))
            done += g
        return out

    def ttft(P, n, ctx, o, b, e, mix=1.0):
        return o + sum(a + (b * g + e * g * (pos + g / 2) / 1e6) * (mix if n else 1.0) + c * n + kv * n * ctx / 1000
                       for g, pos in chunks(P, n))

    pre = [r for r in rows if r["exp"] == "prefill"]
    engine = all(r.get("engine_prefill_ms") for r in pre)     # the server's own prefill time: GPU only
    if engine:
        X = np.array([[1, r["prompt"]] for r in pre])
        off = np.array([r["ttft_ms"] - r["engine_prefill_ms"] for r in pre])
        (o0, o1), *_ = np.linalg.lstsq(X, off, rcond=None)
        print(f"\noff-GPU part of TTFT (client TTFT - engine prefill): {o0:.1f} + {o1:.4f} P ms "
              f"(at 4K: {o0 + 4096 * o1:.0f} ms, at 30K: {o0 + 30000 * o1:.0f} ms); the fit below is the engine's time")
    X = np.array([[1, r["prompt"], sum(g * (pos + g / 2) for g, pos in chunks(r["prompt"], 0)) / 1e6] for r in pre])
    y = np.array([(r["engine_prefill_ms"] if engine else r["ttft_ms"]) - len(chunks(r["prompt"], 0)) * a for r in pre])
    (o, b, e), *_ = np.linalg.lstsq(X, y, rcond=None)
    print(f"\nprefill: {len(pre)} points, TTFT = {o:.1f} + per chunk ({a:.2f} + {b:.4f} chunk + {e:.3f} chunk x (KV before + chunk/2) / 1e6) ms")
    seen = set()
    for r in pre:
        if r["prompt"] in seen:
            continue
        seen.add(r["prompt"])
        m = np.mean([x["engine_prefill_ms" if engine else "ttft_ms"] for x in pre if x["prompt"] == r["prompt"]])
        p = ttft(r["prompt"], 0, 0, o, b, e)
        print(f"   P {r['prompt']:6d}   measured {m:7.1f}   model {p:7.1f}   ({p / m - 1:+.0%})")

    mix = [r for r in rows if r["exp"] == "mixed"]
    if mix:
        print("\nmixed (check, not fitted): TTFT of a prompt prefilled next to n decoding requests")
        errs = []
        for r in mix:
            ms = ttft(r["prompt"], r["n"], r["context"], o, b, e)
            errs.append(ms / r["ttft_ms"] - 1)
            print(f"   n {r['n']:2d}  P {r['prompt']:6d}   measured {r['ttft_ms']:7.1f}   model {ms:7.1f}   ({errs[-1]:+.0%})")
        print(f"   error median {np.median(np.abs(errs)):.0%}")
        # mixed batches: the prompt part's slowdown, fitted (median over the rows), then the check again
        ratios = [(r["ttft_ms"] - ttft(r["prompt"], r["n"], r["context"], o, 0, 0))
                  / (ttft(r["prompt"], r["n"], r["context"], o, b, e) - ttft(r["prompt"], r["n"], r["context"], o, 0, 0))
                  for r in mix]
        mixf = float(np.median(ratios))
        errs = [ttft(r["prompt"], r["n"], r["context"], o, b, e, mixf) / r["ttft_ms"] - 1 for r in mix]
        print(f"   with prompt cost x {mixf:.2f} in mixed steps: error median {np.median(np.abs(errs)):.0%}, "
              f"max {np.max(np.abs(errs)):.0%} (P >= 4096: max {max(abs(x) for x, r in zip(errs, mix) if r['prompt'] >= 4096):.0%})")
    else:
        mixf = 1.0

    slot = a + c * args.slots + kv * args.slots * args.context / 1000
    print(f"\nProfile(step_ms={a:.2f}, step_prefill_ms={b:.4f}, step_seq_ms={c:.3f}, step_kv_ms={kv:.4f}, "
          f"step_tokens={T}, step_attn_ms={e:.3f}, step_mix={mixf:.2f}, overhead_ms={max(0.0, o):.1f})")
    print(f"slot-engine equivalent ({args.slots} decoding at context {args.context:g}): "
          f"Profile(decode_ms={slot:.2f}, prefill_ms={b:.4f}, overhead_ms={max(0.0, o):.1f})")
    print(f"KV pool: {server.get('kv_cache_tokens')} tokens")


if __name__ == "__main__":
    main()
