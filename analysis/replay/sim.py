"""Closed-loop discrete-event replay of agent sessions on one GPU server.

Each request becomes ready when the session's previous request finishes plus the recorded
tool or human gap, so scheduling delay feeds back into the session. The server has `slots`
concurrent requests and a KV pool of `kv_tokens`. A session's prefix stays in the pool between
requests (evictable, tail first) and later requests pay prefill only for what is missing.

Simplifications: a request reserves prompt + completion at start, and is preempted only by a
more urgent request (Config.preempt, off by default), never to make room for its own output;
decode speed does not depend on batch size; prefixes are per-session (no
sharing across sessions); subagent requests are not replayed (extract.py drops them, their
time stays in the parent's tool gap).
"""

from __future__ import annotations

import bisect
import heapq
import math
import random
import statistics
import zlib
from collections import defaultdict, deque
from collections.abc import Callable
from dataclasses import dataclass, field


@dataclass(frozen=True)
class Profile:
    decode_ms: float      # per output token, per request
    prefill_ms: float     # per uncached prompt token
    reload_ms: float | None = None  # per token reloaded from a CPU tier; None = no tier, recompute
    overhead_ms: float = 0.0        # per request, on top of prefill and decode
    # Step engine (vLLM's continuous batching with chunked prefill), used when step_ms is set: the GPU runs
    # steps of at most step_tokens tokens, one for each decoding request and the rest prompt chunks (oldest
    # request first), each taking step_ms + step_prefill_ms x prompt tokens + step_seq_ms x decoding requests
    # + step_kv_ms x thousands of KV tokens they read. decode_ms and prefill_ms are then unused, and
    # overhead_ms is a per-request wait off the GPU (tokenizing, scheduling).
    step_ms: float | None = None
    step_prefill_ms: float = 0.0
    step_seq_ms: float = 0.0
    step_kv_ms: float = 0.0
    step_tokens: int = 2048
    step_attn_ms: float = 0.0   # prompt chunks' attention: per million (chunk token x KV token before it) pairs
    step_mix: float = 1.0       # a step's prompt cost x this when requests are also decoding in it (mixed batches)
    # What "time alone" (call_time: deadlines, the history tables' estimates) means on the step engine: the time
    # with every step shared by ref_batch - 1 other decoding requests at ref_context, i.e. on a typically busy
    # server rather than an empty one (1: empty). The slot engine's decode_ms is already a per-slot rate.
    ref_batch: int = 1
    ref_context: float = 16000.0


def call_time(profile: Profile, uncached: float, prompt: float, completion: float) -> float:
    """Seconds one call takes alone on the server: its uncached prompt, then its output."""
    p = profile
    if p.step_ms is None:
        return (p.overhead_ms + p.prefill_ms * uncached + p.decode_ms * completion) / 1000
    others = max(0, p.ref_batch - 1)
    shared = p.step_ms + others * (p.step_seq_ms + p.step_kv_ms * p.ref_context / 1000)   # a step's cost for the others
    chunk = max(1.0, p.step_tokens - others)
    work = p.step_prefill_ms * uncached + p.step_attn_ms * uncached * (prompt - uncached + uncached / 2) / 1e6
    prefill = max(1.0, uncached / chunk) * shared + work * (p.step_mix if others else 1.0)   # as the engine: fluid steps
    n = max(0.0, completion - 1)                 # the first output token comes with the last prompt chunk
    decode = n * (shared + p.step_seq_ms) + p.step_kv_ms * n * (prompt + n / 2) / 1000
    return (p.overhead_ms + prefill + decode) / 1000


@dataclass(frozen=True)
class Policy:
    kind: str                 # fcfs | returning | las | edf | llf | srpt
    calls: bool = False       # true remaining-call count (else the Cheap table)
    gaps: bool = False        # true future tool gaps
    tokens: bool = False      # true future service, including this call's completion length
    predicted: bool = False   # a predictor's remaining time (Config.pred_*) instead of the flags above
    lookahead: int | None = None  # true service and gaps for the next k requests of the turn (this one
                                  # included), historical averages beyond; overrides the three flags
    pure: bool = False        # no deadline logic: a turn judged lost is not pushed behind the others
    scope: str | None = None  # how much of a session's future is true when a deadline covers the whole session
                              # (the oracle decomposition): "cur" = the calls left in the current user turn, the
                              # later turns from the history table; "count" = the same plus the true number of
                              # later turns, each at the average size. Everything else stays historical.
    forecast: str | None = None   # remaining calls from a fitted admission forecaster instead of the Cheap
                                  # table: "first" = first user turn of a session only (what the predictor
                                  # was built for; later turns fall back to Cheap), "all" = every turn,
                                  # "online" = the online forecaster's estimate at this request's admission


POLICIES = {
    "fcfs": Policy("fcfs"),
    "returning": Policy("returning"),
    "las": Policy("las"),
    "edf": Policy("edf"),
    "llf_cheap": Policy("llf"),
    "srpt_cheap": Policy("srpt"),
    "llf_calls": Policy("llf", calls=True),
    "llf_gaps": Policy("llf", gaps=True),
    "llf_tokens": Policy("llf", tokens=True),
    "llf_oracle": Policy("llf", True, True, True),
    "srpt_calls": Policy("srpt", calls=True),
    "srpt_gaps": Policy("srpt", gaps=True),
    "srpt_tokens": Policy("srpt", tokens=True),
    "srpt_oracle": Policy("srpt", True, True, True),
    "llf_pred": Policy("llf", predicted=True),
    "srpt_pred": Policy("srpt", predicted=True),
    # EDF, with deadlines in the same Config.tie_s bucket ordered by predicted remaining time; EDF's no-early-give-up
    "edf_srpt_pred": Policy("edf_srpt", predicted=True),
    # EDF's order, but a turn is given up (waits behind all others) once now + remaining time > deadline:
    # the true remaining time, or a predictor's (its Config.pred_quantile sample)
    "edf_giveup_oracle": Policy("edf_giveup", True, True, True),
    "edf_giveup_pred": Policy("edf_giveup", predicted=True),
    # baselines from the literature (Config.pin="ttl" and eviction="cachewise" complete them)
    "continuum": Policy("continuum"),   # Continuum: pinned sessions first, then program (session) arrival order
    "fewest": Policy("fewest"),         # CacheWise: the request needing the fewest extra cache tokens first
    # shortest remaining time first for mean latency (JCT): the fair comparison with attained service
    "psrpt_cheap": Policy("srpt", pure=True),
    "psrpt_oracle": Policy("srpt", True, True, True, pure=True),
}
LOOKAHEAD_DEPTHS = (1, 2, 4, 8)
POLICIES["psrpt_calls"] = Policy("srpt", calls=True, pure=True)
for _fam, _kind, _pure in (("llf", "llf", False), ("srpt", "srpt", False), ("psrpt", "srpt", True)):
    POLICIES[f"{_fam}_predfirst"] = Policy(_kind, pure=_pure, forecast="first")
    POLICIES[f"{_fam}_predall"] = Policy(_kind, pure=_pure, forecast="all")
    POLICIES[f"{_fam}_online"] = Policy(_kind, pure=_pure, forecast="online")
    POLICIES[f"{_fam}_ucur"] = Policy(_kind, pure=_pure, scope="cur")
    POLICIES[f"{_fam}_ucount"] = Policy(_kind, pure=_pure, scope="count")
for _k in LOOKAHEAD_DEPTHS:
    POLICIES[f"llf_la{_k}"] = Policy("llf", lookahead=_k)
    POLICIES[f"srpt_la{_k}"] = Policy("srpt", lookahead=_k)
    POLICIES[f"psrpt_la{_k}"] = Policy("srpt", lookahead=_k, pure=True)
EVICTIONS = ("lru", "cheap", "oracle", "cachewise", "size_oracle", "size_cheap", "online")
STEP_CAP = 12     # steps 0..11 each get their own Cheap bucket; later ones share one per doubling
ENGINE_EPS_S = 1e-6   # step engine: what is due within this is done now (a step lasts ~10-100 ms)
NEVER_S = 86400.0     # next use of a session that never returns, in the Cheap gap tables
MIN_BUCKET = 20


@dataclass(slots=True)
class Req:
    prompt: int
    base: int             # tokens of this prompt a resident prefix could cover
    completion: int
    gap: float | None     # seconds after this request until the next; None = session ends
    cat: str              # tool category that set the gap, "__none__" if the model stopped
    prev_cat: str
    step: int             # position in its turn
    turn: int
    last_in_turn: bool
    ideal: float = 0.0    # service time with the prefix fully resident
    rem_calls: int = 0    # from this request to the end of the turn, inclusive
    rem_service: float = 0.0
    rem_gaps: float = 0.0
    nxt: "Req | None" = field(default=None, compare=False, repr=False)  # next request of the turn
    uturn: int = 0        # which user message this request answers (0 = the session's first), whatever the deadline unit
    rem_uturn: int = 0    # requests left in this user turn, this one included
    fut_turns: int = 0    # user turns still to come after this one
    fut_calls: int = 0    # requests in those later turns
    pred_first: float = 0.0   # forecast remaining calls (this one included), first user turns only; 0 = none
    pred_all: float = 0.0     # the same, from a forecaster fitted on every turn
    pred_online: float = 0.0  # online forecaster at this request's admission: remaining calls, this one included
    pred_stall: float = -1.0  # online forecaster when this request's response completes: wall time of its round (s)


@dataclass(slots=True)
class TurnMeta:
    """What is known when a turn is admitted (model, prompt) and how it turned out, for fitting a forecaster."""
    model: str | None
    prompt: int           # provider prompt tokens of the turn's first request
    calls: int            # requests in the turn
    tools: int            # tool calls it emitted
    duration_ms: int      # first request's start to last request's end


@dataclass
class Session:
    sid: str
    arrival: float
    reqs: list[Req]
    z: list[float]        # per turn: duration with no contention
    harness: str | None = None
    turns: list[TurnMeta] = field(default_factory=list)


def reply_time(spec: str) -> Callable[[str, int, float], float]:
    """How long a user takes to reply between turns: (session, turn, recorded seconds) -> seconds.
    "recorded" keeps the trace's own pause, "scale:K" multiplies it, and "fixed:S", "exp:MEAN"
    and "lognormal:MEDIAN,SIGMA" replace it. Drawn values depend only on session and turn, so
    every policy and every run sees the same pauses."""
    kind, _, arg = spec.partition(":")
    nums = [float(x) for x in arg.split(",")] if arg else []
    draw = lambda sid, turn: random.Random(zlib.crc32(f"{sid}:{turn}".encode()))
    if kind == "recorded" and not nums:
        return lambda sid, turn, rec: rec
    if kind == "scale" and len(nums) == 1:
        return lambda sid, turn, rec: nums[0] * rec
    if kind == "fixed" and len(nums) == 1:
        return lambda sid, turn, rec: nums[0]
    if kind == "exp" and len(nums) == 1:
        return lambda sid, turn, rec: draw(sid, turn).expovariate(1 / nums[0])
    if kind == "lognormal" and len(nums) == 2:
        return lambda sid, turn, rec: draw(sid, turn).lognormvariate(math.log(nums[0]), nums[1])
    raise ValueError(f"reply time {spec!r}: use recorded, scale:K, fixed:S, exp:MEAN or lognormal:MEDIAN,SIGMA")


def build_sessions(raw: list[dict], profile: Profile, max_think_s: float = 3600.0,
                   reply: Callable[[str, int, float], float] | None = None, unit: str = "turn") -> list[Session]:
    """Sessions from extract.py's records; arrivals are seconds after the first session starts.
    `reply` (see reply_time) sets the pause before each new user message, capped at `max_think_s`.
    `unit` is what a deadline covers: each "turn", or the whole "session" (one turn, with the
    user's pauses as waits inside it)."""
    if unit not in ("turn", "session"):
        raise ValueError(f"unit {unit!r}: use turn or session")
    t0 = min(s["start"] for s in raw)
    out = []
    for s in sorted(raw, key=lambda s: (s["start"], s["sid"])):
        reqs, rs, turn, step, uturns = [], s["requests"], -1, 0, []
        for i, r in enumerate(rs):
            if i == 0 or (r["user"] and unit == "turn"):
                turn, step = turn + 1, 0
            uturns.append((uturns[-1] + 1 if uturns else 0) if i and r["user"] else (uturns[-1] if uturns else 0))
            base = 0
            if i:
                base = r["lcp"] + (rs[i - 1]["completion"] if r["append"] else 0)
            nxt = rs[i + 1] if i + 1 < len(rs) else None
            gap = None if nxt is None else r["gap"] / 1000
            user_next = nxt is not None and nxt["user"]
            ends_turn = nxt is None or (user_next and unit == "turn")
            if user_next:
                if reply is not None:
                    gap = reply(s["sid"], i + 1, gap)
                gap = min(gap, max_think_s)   # a long-idle session is effectively a new one
            reqs.append(Req(r["prompt"], min(base, r["prompt"]), r["completion"], gap, r["cat"],
                            rs[i - 1]["cat"] if i else "__start__", step, turn, ends_turn))
            step += 1
        for a, b in zip(reqs, reqs[1:]):
            if not a.last_in_turn:
                a.nxt = b
        _user_turns(reqs, uturns)
        out.append(Session(s["sid"], (s["start"] - t0) / 1000, reqs, _annotate(reqs, profile),
                           s.get("harness"), _turn_meta(rs, reqs)))
    return out


def _user_turns(reqs: list[Req], uturns: list[int]) -> None:
    """Where each user message's turn starts and ends, which a session-level deadline otherwise hides:
    the requests left in this user turn, and the turns and requests still to come after it."""
    last, left, later = uturns[-1], 0, 0         # `later` counts the requests of turns after the current one
    for i in range(len(reqs) - 1, -1, -1):
        r, u = reqs[i], uturns[i]
        if i + 1 < len(reqs) and uturns[i + 1] != u:
            later += left                        # stepped back into the previous user turn: the one just left is "later"
            left = 0
        left += 1
        r.uturn, r.rem_uturn, r.fut_turns, r.fut_calls = u, left, last - u, later


def _turn_meta(raw: list[dict], reqs: list[Req]) -> list[TurnMeta]:
    first: dict[int, int] = {}
    last: dict[int, int] = {}
    for i, r in enumerate(reqs):
        first.setdefault(r.turn, i)
        last[r.turn] = i
    return [TurnMeta(raw[a].get("model"), raw[a].get("provider_prompt") or raw[a]["prompt"], b - a + 1,
                     sum(raw[i].get("n_tools") or 0 for i in range(a, b + 1)), raw[b].get("end", 0) - raw[a].get("start", 0))
            for t, a in sorted(first.items()) for b in (last[t],)]


def _annotate(reqs: list[Req], profile: Profile) -> list[float]:
    """Fill each request's remaining-work fields, and return each turn's no-contention duration."""
    z: dict[int, float] = {}
    calls, service, gaps = 0, 0.0, 0.0
    for r in reversed(reqs):
        if r.last_in_turn:
            calls, service, gaps = 0, 0.0, 0.0
        else:
            gaps += r.gap
        r.ideal = call_time(profile, r.prompt - r.base, r.prompt, r.completion)
        calls += 1
        service += r.ideal
        r.rem_calls, r.rem_service, r.rem_gaps = calls, service, gaps
        z[r.turn] = service + gaps
    return [z[t] for t in sorted(z)]


def step_bucket(step: int) -> int:
    """12, 13, 14, ... for steps 12-23, 24-47, 48-95, ...: a session can run to hundreds of steps."""
    return step if step < STEP_CAP else STEP_CAP + int(math.log2(step / STEP_CAP))


class Cheap:
    """Historical averages from training sessions: what a system knows without a predictor."""

    def __init__(self, sessions: list[Session], profile: Profile):
        self.profile = profile
        by_key, by_step, gaps = defaultdict(list), defaultdict(list), defaultdict(list)
        completions, news, prompts, tool_gaps = [], [], [], []
        by_user_turn, turn_sizes = defaultdict(list), []      # per user turn, not per request
        for s in sessions:
            started = set()
            for r in s.reqs:
                if r.uturn not in started:
                    started.add(r.uturn)
                    by_user_turn[step_bucket(r.uturn)].append(r.fut_calls)
                    turn_sizes.append(r.rem_uturn)
                k = step_bucket(r.step)
                by_key[(k, r.prev_cat)].append(r.rem_calls)
                by_step[k].append(r.rem_calls)
                completions.append(r.completion)
                news.append(r.prompt - r.base)
                prompts.append(r.prompt)
                if r.gap is not None and not r.last_in_turn:
                    tool_gaps.append(r.gap)
                gaps[r.cat if r.gap is None or not r.last_in_turn else "__none__"].append(
                    NEVER_S if r.gap is None else r.gap)
        self.calls = {k: sum(v) / len(v) for k, v in by_key.items() if len(v) >= MIN_BUCKET}
        self.calls_step = {k: sum(v) / len(v) for k, v in by_step.items()}
        self.fut_calls_by_turn = {k: sum(v) / len(v) for k, v in by_user_turn.items() if len(v) >= MIN_BUCKET}
        every = [x for v in by_user_turn.values() for x in v]
        self.fut_calls_all = sum(every) / len(every) if every else 0.0
        self.calls_per_uturn = sum(turn_sizes) / len(turn_sizes) if turn_sizes else 1.0
        self.completion = sum(completions) / len(completions)
        self.gap = sum(tool_gaps) / len(tool_gaps)
        self.service = call_time(profile, sum(news) / len(news), sum(prompts) / len(prompts), self.completion)
        self.gaps, self.tail_sums = {}, {}
        for cat, v in gaps.items():
            v.sort()
            tail = [0.0] * (len(v) + 1)
            for i in range(len(v) - 1, -1, -1):
                tail[i] = tail[i + 1] + v[i]
            self.gaps[cat], self.tail_sums[cat] = v, tail

    def remaining_calls(self, r: Req) -> float:
        k = step_bucket(r.step)
        return max(1.0, self.calls.get((k, r.prev_cat), self.calls_step.get(k, 1.0)))

    def future_calls(self, uturn: int) -> float:
        """Requests expected in the user turns after this one, from the turn index alone: the average over
        training sessions that reached this turn (so it conditions on survival). Sparse late turns borrow
        the nearest earlier turn that has enough sessions."""
        for k in range(step_bucket(uturn), -1, -1):
            if k in self.fut_calls_by_turn:
                return self.fut_calls_by_turn[k]
        return self.fut_calls_all

    def time_to_next_use(self, cat: str, elapsed: float) -> float:
        """Mean residual gap: E[G - t | G > t] for this tool category, given t already elapsed."""
        v = self.gaps.get(cat) or self.gaps.get("Other")
        if v is None:
            return NEVER_S
        tail = self.tail_sums[cat if cat in self.gaps else "Other"]
        i = bisect.bisect_right(v, elapsed)
        return NEVER_S if i == len(v) else tail[i] / (len(v) - i) - elapsed


def estimate_windowed(r: Req, k: int, cheap: Cheap) -> float:
    """Remaining time in this turn when the next `k` requests are known exactly (their service and
    the gap after each) and the rest of the turn is a historical average. Exact once the window
    reaches the end of the turn, so a deep enough window equals the full oracle."""
    total, cur = 0.0, r
    for _ in range(k):
        total += cur.ideal
        if cur.nxt is None:
            return total
        total += cur.gap
        cur = cur.nxt
    return total + cheap.service + (cheap.remaining_calls(cur) - 1) * (cheap.service + cheap.gap)


def estimate_remaining(r: Req, p: Policy, cheap: Cheap, profile: Profile) -> float:
    """Remaining time in this turn, each ingredient either true (the policy's flags) or historical."""
    if p.lookahead is not None:
        return estimate_windowed(r, p.lookahead, cheap)
    n = float(r.rem_calls) if p.calls else cheap.remaining_calls(r)
    if p.scope:                       # a session-level deadline: split the remaining calls into this user turn and the rest
        later = cheap.future_calls(r.uturn) if p.scope == "cur" else r.fut_turns * cheap.calls_per_uturn
        n = float(r.rem_uturn) + later
    if p.forecast:
        forecast = getattr(r, f"pred_{p.forecast}")
        n = forecast if forecast > 0 else n
    current = r.ideal if p.tokens else call_time(profile, r.prompt - r.base, r.prompt, cheap.completion)
    later = r.rem_calls - 1
    service = (r.rem_service - r.ideal) / later if p.tokens and later else cheap.service
    gap = r.rem_gaps / later if p.gaps and later else cheap.gap
    return current + (n - 1) * (service + gap)


def arrival_time(t: float, cfg: "Config") -> float:
    """When a session starts in the simulation: compressed, then squeezed toward its window's start."""
    t /= cfg.compress
    if cfg.burst == 1.0:
        return t
    if cfg.burst < 1.0:
        raise ValueError(f"burst {cfg.burst}: use 1 (as recorded) or more")
    k = math.floor(t / cfg.burst_window_s) * cfg.burst_window_s
    return k + (t - k) / cfg.burst


@dataclass
class Config:
    slots: int
    kv_tokens: float
    profile: Profile
    policy: str = "fcfs"
    eviction: str = "lru"
    deadline_mode: str = "class"     # class: a random class's budget; proportional: slack * z
    budgets: tuple[float, ...] = (math.inf,)
    slack: float = 2.0
    seed: int = 0
    compress: float = 1.0            # session start offsets are divided by this
    # Burstier arrivals, same sessions and mean load: the (compressed) timeline is cut into windows of
    # burst_window_s and each window's session starts are squeezed into its first 1/burst; 1 = as recorded
    burst: float = 1.0
    burst_window_s: float = 600.0
    closed: int | None = None        # at most this many sessions alive; arrivals are ignored
    preempt: str = "none"            # none, or priority: a waiting request that does not fit may
                                     # preempt running ones the policy ranks below it
    # A stand-in for a predictor of each request's remaining time, for the *_pred policies: samples
    # are the true remaining time x a bias shared by the whole session (the predictor's error, which
    # the scheduler cannot see) x a per-sample spread (its stated uncertainty, which it can). Sessions
    # differ in how predictable they are: error sigma = pred_error x a lognormal(0, 0.5) factor.
    pred_error: float = 0.0
    pred_quantile: float = 0.5      # which of the sorted samples is the estimate (0.5: the median); a low one
                                     # gives up on a turn only when even an optimistic forecast misses
    # A real forecaster's output instead of the stand-in: (sid, request index) -> (actual, p10, p50, p90) of the turn's
    # time left, or (actual, {probability: quantile}) read off at pred_quantile (give up when P(finish) < pred_quantile)
    # time left (scripts/turn_forecast_export.py). Its error ratio (quantile / actual) scales the replay's own
    # remaining time; the quantile is pred_quantile on a lognormal through p10/p50/p90, the stated sigma
    # ln(p90/p10) / 2.563. A request it has no forecast for is never given up on.
    pred_table: dict | None = None
    pred_shrink: float = 1.0         # pred_table {probability: quantile}: scale the quantile by this (< 1 recalibrates an
                                     # overconfident forecaster, so give-up acts only when the turn is surely late)
    prefill_order: str = "arrival"   # step engine: which prompts fill a step's token budget first (arrival | deadline)
    # Backfilling: when the first call in line does not fit in memory, start a later one (in the policy's order) that
    # fits in the free memory as it is (it evicts nothing), and whose expected time leaves the first call its slack:
    # it must end before the first call's deadline less that call's own time alone (no condition if that is past).
    backfill: bool = False
    backfill_depth: int = 64
    giveup_gate: float | None = None   # edf_giveup_pred: act on a forecast only if its stated sigma is at most this
    giveup_pressure_s: float | None = None  # edf_giveup: give up only within this long of the pool last being
                                     # short of memory (an eviction, or a request waiting for room)
    tie_s: float = 60.0              # edf_srpt: deadlines within one bucket of this width count as tied
    pred_samples: int = 8
    pred_calibrated: bool = True     # the spread matches the session's own error; else it is pred_error for all
    pred_gate: float | None = None   # llf only: if the samples' coefficient of variation exceeds this, treat
                                     # the request as EDF would (no remaining time: order by deadline, no early give-up)
    # Predictive KV offload, with a CPU tier (profile.reload_ms). When a call ends and the session's next
    # gap is predicted to last at least offload_after_s, its cache moves to CPU at once; a reload is started
    # at the predicted return - transfer time - prefetch_margin_s if the GPU has free room then (it evicts
    # nothing). A call that starts before its reload is done waits for the rest of it. The prediction is the
    # true gap x lognormal(0, gap_error), drawn per gap; a session's end is predicted as an endless gap.
    offload_after_s: float | None = None
    prefetch_margin_s: float = 1.0
    gap_error: float = 0.0
    # Gaps differ in how predictable they are: with gap_spread > 0 each gap's error sigma is gap_error x
    # lognormal(0, gap_spread), and the predictor states a sigma for it, off from the true one by a factor
    # lognormal(0, gap_stated_noise). gap_gate: act on a prediction (offload, prefetch) only when its stated
    # sigma is at most this; otherwise the cache stays where it is and eviction deals with it as without one.
    gap_spread: float = 0.0
    gap_stated_noise: float = 0.0
    gap_gate: float | None = None
    # A realistic CPU tier (needs profile.reload_ms). cpu_tokens: its capacity; every prefix is written to it
    # as it is computed (as LMCache does), least recently used sessions' copies are cut when it is full, and
    # a reload covers only what is still there. shared_link: reloads and prefetches queue on one GPU-CPU
    # link instead of each running at full speed.
    cpu_tokens: float = math.inf
    shared_link: bool = False
    # Continuum's KV time-to-live: after a tool call the session's cache cannot be evicted for
    # tau* = argmax_tau P(tool done by tau) x (recent queueing delay + cost to restore the cache) - tau (the paper's
    # objective divided by the request's memory share, with its memoryfulness factor eta taken as 1),
    # P from the tool category's training-week gaps; with no other room, the latest-arrived pinned
    # session is evicted first.
    pin: str = "none"                # none | ttl
    # One GPU computes prompts one at a time: vLLM's prefill uses the whole GPU, so a request's uncached
    # prompt waits for the prefills ahead of it instead of every slot prefilling at full speed in parallel.
    # Decode stays per slot; use a decode speed measured under load, which already includes the stalls
    # other requests' prefills cause.
    shared_prefill: bool = False


@dataclass
class TurnResult:
    arrival: float
    latency: float
    budget: float
    z: float
    missed: bool
    feasible: bool


class _State:
    __slots__ = ("s", "idx", "i", "resident", "idle_since", "next_use", "cat", "attained", "turn_arrival", "deadline",
                 "resume", "loaded_at", "prefetch_tokens", "prefetch_seq", "cpu", "cpu_touch", "pin_until",
                 "session_start", "pred")

    def __init__(self, s: Session, idx: int):
        self.s, self.idx, self.i, self.resident = s, idx, 0, 0
        self.idle_since = self.next_use = 0.0
        self.cat = "__none__"
        self.pred = -1.0              # online forecast of the stall its last finished request is in (-1 = none)
        self.attained = self.turn_arrival = self.deadline = 0.0
        self.resume = None   # (prompt, base, completion) of a preempted request still to finish
        self.loaded_at = 0.0       # when a reload from CPU in progress completes
        self.prefetch_tokens = 0   # cache offloaded to CPU, waiting for its prefetch
        self.prefetch_seq = -1     # the prefetch event that is still current
        self.cpu = 0               # prefix tokens held in a finite CPU tier
        self.cpu_touch = 0.0
        self.pin_until = -1.0      # Continuum: no eviction before this
        self.session_start = 0.0


class _Run:
    """A request on the step engine: prompt tokens still to compute, output tokens still to come, the KV
    tokens it reads per step, when it can start (after reloads and transfers), and its admission order."""
    __slots__ = ("st", "pre", "dec", "ctx", "ready", "order", "start")

    def __init__(self, st, pre, dec, ctx, ready, order, start):
        self.st, self.pre, self.dec, self.ctx, self.ready, self.order, self.start = st, pre, dec, ctx, ready, order, start


class Simulator:
    def __init__(self, sessions: list[Session], cfg: Config, cheap: Cheap | None = None, planner=None):
        self.cfg, self.cheap = cfg, cheap
        self.planner = planner     # planner.RolloutPlanner: picks among the best few ready requests
        self.policy = POLICIES[cfg.policy]
        self.sessions = sessions
        self.ready: list = []
        self.demoted: list = []
        self.idle: dict[int, _State] = {}
        self.events: list = []
        self.recorder = None      # optional callable(sim, now), called before each event (scripts/scheduler_gif_real.py)
        self.trace: list | None = None   # optional decision log: (time, kind, session index, details)
        self.seq = 0
        self.used = 0.0
        self.running = 0
        self.turns: list[TurnResult] = []
        self.busy: list[tuple[float, float]] = []
        self.tokens_prompt = self.tokens_hit = self.tokens_evicted = 0.0
        self.alive = 0
        self.pending: list[int] = []
        self.states = [_State(s, i) for i, s in enumerate(sessions)]
        self.active: dict[int, dict] = {}   # running requests, by session
        self.preemptions = 0
        self.tokens_offloaded = self.prefetches = 0
        self.last_squeeze = -math.inf          # last time the pool was short of memory
        self.backfills = 0                     # calls started ahead of a blocked first call (Config.backfill)
        self.pred_missing = 0                  # requests the real forecast table has nothing for
        self.gated = 0                        # predictions the confidence gate turned down
        self.reload_late = 0                  # requests that waited for a prefetch still copying in
        self.transfer_wait = 0.0
        self.cpu_used = 0.0
        self.link_free = 0.0                  # when the shared GPU-CPU link is next idle
        self.link_wait = 0.0
        self.prefill_free = 0.0               # when the GPU is next free to compute a prompt
        self.prefill_wait = 0.0
        self.tokens_cpu_hit = 0.0
        self.recent_waits: deque = deque(maxlen=100)   # Continuum's sliding window of queueing delay
        self.pinned_evicted = 0
        finite_cpu = cfg.cpu_tokens < math.inf or cfg.shared_link
        if finite_cpu and cfg.profile.reload_ms is None:
            raise ValueError("cpu_tokens and shared_link describe a CPU tier: use a profile with reload_ms")
        if cfg.offload_after_s is not None and cfg.profile.reload_ms is None:
            raise ValueError("predictive offload needs a CPU tier: a profile with reload_ms")
        if cfg.preempt not in ("none", "priority"):
            raise ValueError(f"preempt {cfg.preempt!r}: use none or priority")
        self.stepped = cfg.profile.step_ms is not None
        self.runs: dict[int, _Run] = {}       # step engine: running requests' progress, by session
        self.eng_t, self.eng_seq, self.run_order = 0.0, -1, 0
        if self.stepped and (cfg.shared_prefill or cfg.preempt != "none" or planner is not None):
            raise ValueError("the step engine models prefill itself and has no preemption or planner yet: "
                             "use shared_prefill=False, preempt='none', no planner")

    def _push(self, t: float, kind: str, st: _State) -> int:
        self.seq += 1
        heapq.heappush(self.events, (t, self.seq, kind, st.idx))
        return self.seq

    def run(self) -> "Simulator":
        cfg = self.cfg
        if cfg.closed is None:
            for st in self.states:
                self._push(arrival_time(st.s.arrival, cfg), "ready", st)
        else:
            self.pending = list(range(len(self.states) - 1, -1, -1))
            for _ in range(min(cfg.closed, len(self.states))):
                self._push(0.0, "ready", self.states[self.pending.pop()])
        while self.events:
            now, seq, kind, idx = heapq.heappop(self.events)
            if self.recorder is not None:
                self.recorder(self, now)
            st = self.states[idx]
            if kind == "finish" and self.active.get(idx, {}).get("seq") != seq:
                continue                                  # its request was preempted
            if kind == "engine" and seq != self.eng_seq:
                continue                                  # the batch changed since it was set
            if self.stepped:
                self._advance(now)
                self._settle(now)
                if kind == "engine":
                    self._dispatch(now)
                    self._reschedule(now)
                    continue
            if kind == "ready":
                self._on_ready(st, now)
                if self.planner is not None:
                    self.planner.on_ready(self, st, now)
            elif kind == "prefetch":
                if seq != st.prefetch_seq:
                    continue                              # superseded by a later offload
                self._on_prefetch(st, now)
            else:
                self._on_finish(st, now)
            self._dispatch(now)
            if self.stepped:
                self._reschedule(now)
        return self

    # --- step engine -------------------------------------------------------------------------------
    # Between two events the batch is fixed, so every step takes the same time and each running request
    # moves at a constant rate: one token per step when decoding, its share of the step's prompt budget
    # when prefilling. _advance moves everyone to `now`, _settle ends what is done, _reschedule sets the
    # next completion (or the next request to become ready) as an "engine" event.

    def _rates(self, t: float) -> tuple[float | None, list]:
        p = self.cfg.profile
        ready = [r for r in self.runs.values() if r.ready <= t + ENGINE_EPS_S]
        dec = [r for r in ready if r.pre <= 0]
        left, alloc = max(0, p.step_tokens - len(dec)), []
        order = (lambda r: (r.st.deadline, r.order)) if self.cfg.prefill_order == "deadline" else (lambda r: r.order)
        for r in sorted((r for r in ready if r.pre > 0), key=order):
            g = min(r.pre, left)
            if g <= 0:
                break
            alloc.append((r, g))
            left -= g
        if not dec and not alloc:
            return None, []
        prompt = p.step_prefill_ms * sum(g for _, g in alloc) + p.step_attn_ms * sum(g * (r.ctx - r.pre + g / 2) for r, g in alloc) / 1e6
        ms = (p.step_ms + prompt * (p.step_mix if dec else 1.0) + p.step_seq_ms * len(dec)
              + p.step_kv_ms * sum(r.ctx + r.dec / 2 for r in dec) / 1000)     # KV read halfway through what is left
        return ms / 1000, [(r, 1.0) for r in dec] + alloc

    def _advance(self, now: float) -> None:
        dt, start = now - self.eng_t, self.eng_t
        self.eng_t = now
        if dt <= 0 or not self.runs:
            return
        tau, rates = self._rates(start)
        if tau is None:
            return
        steps = dt / tau
        for r, g in rates:
            if r.pre > 0:
                r.pre = max(0.0, r.pre - g * steps)
            else:
                r.dec = max(0.0, r.dec - steps)
                r.ctx += steps

    def _settle(self, now: float) -> None:
        """End what is done, counting anything due within ENGINE_EPS_S as done: at a clock of 1e5 s, a
        completion nanoseconds away would round to `now` and never be reached."""
        tau, rates = self._rates(now)
        if tau is not None:
            for r, g in rates:
                if r.pre > 0 and r.pre / g * tau < ENGINE_EPS_S:
                    r.pre = 0.0
        tau = tau or 0.0
        done = [r for r in self.runs.values()
                if r.pre <= 0 and r.dec * tau < ENGINE_EPS_S and r.ready <= now + ENGINE_EPS_S]
        for r in sorted(done, key=lambda r: r.order):
            del self.runs[r.st.idx]
            r.st.attained += now - r.start
            self.busy.append((r.start, now - r.start))
            self._on_finish(r.st, now)

    def _reschedule(self, now: float) -> None:
        if not self.runs:
            return
        tau, rates = self._rates(now)
        waits = [r.ready - now for r in self.runs.values() if r.ready > now + ENGINE_EPS_S]
        if tau is not None:
            waits += [r.pre / g * tau if r.pre > 0 else r.dec * tau for r, g in rates]
        if waits:
            r0 = next(iter(self.runs.values()))
            self.eng_seq = self._push(now + max(ENGINE_EPS_S, min(waits)), "engine", r0.st)

    def _budget(self, st: _State, turn: int) -> float:
        cfg = self.cfg
        if cfg.deadline_mode == "proportional":
            return cfg.slack * st.s.z[turn]
        h = zlib.crc32(f"{cfg.seed}:{st.s.sid}:{turn}".encode())
        return cfg.budgets[h % len(cfg.budgets)]

    def _on_ready(self, st: _State, now: float) -> None:
        r = st.s.reqs[st.i]
        if r.step == 0:
            st.turn_arrival, st.attained = now, 0.0
            st.deadline = now + self._budget(st, r.turn)
        if st.i == 0:
            st.session_start = now
        p = self.policy
        est = 0.0
        if p.predicted:
            est = self._predicted_remaining(st, r)
        elif p.kind in ("llf", "srpt", "edf_giveup"):
            est = estimate_remaining(r, p, self.cheap, self.cfg.profile)
        key = {"fcfs": lambda: (now,),
               "returning": lambda: (r.step == 0, now),
               "las": lambda: (st.attained, now),
               "edf": lambda: (st.deadline, now),
               "edf_giveup": lambda: (st.deadline, now),
               "edf_srpt": lambda: (math.floor(st.deadline / self.cfg.tie_s), est, st.deadline, now),
               "llf": lambda: (st.deadline - est, now),
               "srpt": lambda: (est, now),
               "continuum": lambda: (st.pin_until < now, st.session_start, now),
               "fewest": lambda: (r.prompt + r.completion - min(st.resident, r.base), now)}[p.kind]()
        self.seq += 1
        heapq.heappush(self.ready, (key, self.seq, st.idx, now, est))

    def _backfill(self, head, now: float):
        """A later ready call to start while `head` waits for memory (Config.backfill), taken out of the queue; or None."""
        cfg, p = self.cfg, self.cfg.profile
        hst = self.states[head[2]]
        hr = hst.s.reqs[hst.i]
        hp, hb, hc = hst.resume or (hr.prompt, hr.base, hr.completion)
        slack = hst.deadline - now - call_time(p, hp - min(hst.resident, hb), hp, hc)
        free = cfg.kv_tokens - self.used
        taken, found = [], None
        while self.ready and len(taken) < cfg.backfill_depth:
            c = heapq.heappop(self.ready)
            if c[2] == head[2]:
                taken.append(c)
                continue
            st = self.states[c[2]]
            r = st.s.reqs[st.i]
            prompt, base, completion = st.resume or (r.prompt, r.base, r.completion)
            usable = min(st.resident, base)
            need = min(prompt + completion, cfg.kv_tokens) - usable
            guess = self.cheap.completion if self.cheap is not None else completion
            fits = need <= free and (slack <= 0 or call_time(p, prompt - usable, prompt, guess) <= slack)
            if fits and not self._lost(c, now):
                found = c
                break
            taken.append(c)
        for c in taken:
            heapq.heappush(self.ready, c)
        if found is not None:
            self.backfills += 1
        return found

    def _lost(self, item, now: float) -> bool:
        """The policy judges this turn unable to make its deadline."""
        p, st = self.policy, self.states[item[2]]
        return not p.pure and ((p.kind in ("edf", "edf_srpt") and now > st.deadline) or
                               (p.kind in ("llf", "srpt") and now + item[4] > st.deadline) or
                               (p.kind == "edf_giveup" and now + item[4] > st.deadline
                                and (self.cfg.giveup_pressure_s is None or now - self.last_squeeze <= self.cfg.giveup_pressure_s)))

    def _predicted_remaining(self, st: _State, r: Req) -> float:
        """The stand-in predictor's estimate (the median sample), or 0 for a gated-out request."""
        cfg = self.cfg
        truth = r.rem_service + r.rem_gaps
        if cfg.pred_table is not None:
            f = cfg.pred_table.get((st.s.sid, st.i))
            if f is not None and len(f) == 2:            # (actual, {probability: quantile}): read off at pred_quantile
                actual, qs = f
                if not actual or actual <= 0:
                    self.pred_missing += 1
                    return 0.0
                ps = sorted(qs)
                p = min(max(cfg.pred_quantile, ps[0]), ps[-1])
                k = bisect.bisect_left(ps, p)
                if ps[k] == p:
                    q = qs[p]
                else:
                    lo, hi = ps[k - 1], ps[k]
                    q = qs[lo] + (qs[hi] - qs[lo]) * (p - lo) / (hi - lo)
                return truth * max(0.0, q) * cfg.pred_shrink / actual
            if f is None or not f[0] or not f[1] or not f[3] or f[0] <= 0:
                self.pred_missing += 1
                return 0.0
            actual, p10, p50, p90 = f
            stated = max(1e-6, math.log(p90 / p10) / 2.563)
            if cfg.giveup_gate is not None and stated > cfg.giveup_gate:
                self.gated += 1
                return 0.0
            q = p50 * math.exp(statistics.NormalDist().inv_cdf(min(0.999, max(0.001, cfg.pred_quantile))) * stated)
            return truth * q / actual
        if cfg.pred_error <= 0:
            return truth
        session = random.Random(f"{cfg.seed}:{st.s.sid}")
        sigma = cfg.pred_error * math.exp(session.gauss(0, 0.5))      # how predictable this session is
        bias = math.exp(session.gauss(0, sigma))                      # its error, the same for all its requests
        spread = sigma if cfg.pred_calibrated else cfg.pred_error
        draw = random.Random(f"{cfg.seed}:{st.s.sid}:{st.i}")
        samples = sorted(truth * bias * math.exp(draw.gauss(0, spread)) for _ in range(cfg.pred_samples))
        if cfg.pred_gate is not None and self.policy.kind == "llf":
            mean = sum(samples) / len(samples)
            sd = math.sqrt(sum((x - mean) ** 2 for x in samples) / len(samples))
            if mean <= 0 or sd / mean > cfg.pred_gate:
                return 0.0
        if cfg.giveup_gate is not None and self.policy.kind == "edf_giveup" and spread > cfg.giveup_gate:
            return 0.0                                                # not confident: never give up on it
        return samples[min(len(samples) - 1, int(cfg.pred_quantile * len(samples)))]

    def _pop(self, now: float):
        """Best ready request. Turns the policy judges already lost wait behind all the others."""
        while self.ready:
            item = heapq.heappop(self.ready)
            if self._lost(item, now):
                heapq.heappush(self.demoted, (item[3], item[1], item))
                continue
            return item
        return heapq.heappop(self.demoted)[2] if self.demoted else None

    def _queue_ranks(self) -> dict[int, int]:
        """Position of each queued session in dispatch order: known to any real scheduler."""
        ranks = {item[2]: i for i, item in enumerate(sorted(self.ready))}
        n = len(ranks)
        for i, entry in enumerate(sorted(self.demoted)):
            ranks[entry[2][2]] = n + i
        return ranks

    def _score(self, v: _State, now: float, ranks: dict[int, int] | None) -> float:
        """Higher = evict first: for lru time idle, otherwise time until the prefix is next
        needed. A queued session's time comes from its place in line; one in a gap uses the
        true next use (oracle) or the historical mean residual gap (cheap)."""
        e = self.cfg.eviction
        if e == "lru":
            return now - v.idle_since
        if e in ("size_oracle", "size_cheap"):           # GreedyDual-Size style: memory-time freed per second of
            if v.idx in ranks:                           # recompute it costs; time to reuse as the others do
                t = (ranks[v.idx] + 1) * self.cheap.service / self.cfg.slots
            elif e == "size_oracle":
                t = v.next_use - now
            else:
                t = self.cheap.time_to_next_use(v.cat, now - v.idle_since)
            return v.resident * max(t, 1e-3) / max(self._rebuild_s(v.resident), 1e-6)
        if v.idx in ranks:
            return (ranks[v.idx] + 1) * self.cheap.service / self.cfg.slots
        if e == "oracle":
            return v.next_use - now
        if e == "cachewise" and v.cat == "__none__":     # waiting on the user or finished: these go first
            return 1e12 + now - v.idle_since
        elapsed = now - v.idle_since
        if e == "online" and v.pred - elapsed > 0:      # the forecast stall has not run out yet
            return v.pred - elapsed
        return self.cheap.time_to_next_use(v.cat, elapsed)

    def _rebuild_s(self, tokens: float) -> float:
        """Seconds to recompute a prefix of this many tokens (its prompt cost on the engine in use)."""
        p = self.cfg.profile
        if p.step_ms is not None:
            return call_time(p, tokens, tokens, 0) - p.overhead_ms / 1000
        return tokens * p.prefill_ms / 1000

    def _victim(self, now: float, ranks):
        """The idle session to cut next. With Continuum's pins, pinned ones are spared while any other
        has memory left, and then the latest-arrived pinned session goes first."""
        pool = self.idle.values()
        if self.cfg.pin == "ttl":
            free = [v for v in pool if v.pin_until < now]
            if not free:
                self.pinned_evicted += 1
                return max(pool, key=lambda x: (x.session_start, x.idx))
            pool = free
        return max(pool, key=lambda x: self._score(x, now, ranks))

    def _dispatch(self, now: float) -> None:
        cfg = self.cfg
        forced = None
        while self.running < cfg.slots:
            item, forced = (forced, None) if forced is not None else (self._pop(now), None)
            if item is None:
                return
            if self.planner is not None and self.ready:
                item = self._plan(item, now)
            st = self.states[item[2]]
            r = st.s.reqs[st.i]
            prompt, base, completion = st.resume or (r.prompt, r.base, r.completion)
            usable = min(st.resident, base)
            self.used -= st.resident - usable    # a prefix past the shared part is stale
            st.resident = usable
            need = min(prompt + completion, cfg.kv_tokens) - usable
            was_idle = self.idle.pop(st.idx, None) is not None
            short = need - (cfg.kv_tokens - self.used)
            if short > 0 and sum(v.resident for v in self.idle.values()) < short \
                    and not (cfg.preempt == "priority" and self._preempt_for(item, short, now)):
                if was_idle:
                    self.idle[st.idx] = st
                self.last_squeeze = now
                heapq.heappush(self.ready, item)   # head of line waits for memory
                if cfg.backfill:
                    forced = self._backfill(item, now)
                    if forced is not None:
                        continue
                return
            ranks = self._queue_ranks() if short > 0 and cfg.eviction != "lru" else None
            while need > cfg.kv_tokens - self.used:
                v = self._victim(now, ranks)
                take = min(v.resident, need - (cfg.kv_tokens - self.used))
                if self.trace is not None:                # covered by its CPU-tier copy, or lost
                    kept = max(0.0, min(v.cpu, v.resident) - (v.resident - take))
                    self.trace.append((now, "evict", v.idx, dict(tokens=take, cpu=kept, lost=take - kept, for_=st.idx)))
                v.resident -= take
                self.used -= take
                self.tokens_evicted += take
                self.last_squeeze = now
                if v.resident <= 0:
                    del self.idle[v.idx]
            self.used += need
            self.running += 1
            cpu_hit = 0.0
            if cfg.profile.reload_ms is not None:
                cpu_hit = base - usable
                if cfg.cpu_tokens < math.inf:            # only what the CPU tier still holds
                    cpu_hit = max(0, min(st.cpu, base) - usable)
            uncached = prompt - usable - cpu_hit
            if self.trace is not None:
                self.trace.append((now, "start", st.idx, dict(gpu=usable, cpu=cpu_hit, recompute=max(0.0, base - usable - cpu_hit),
                                                              new=prompt - base, deadline=st.deadline, step=r.step,
                                                              waited=now - item[3],
                                                              older=[x[2] for x in self.ready if x[3] < item[3]])))
            compute = 0.0 if self.stepped else cfg.profile.prefill_ms * uncached + cfg.profile.decode_ms * completion
            service = (cfg.profile.overhead_ms + compute + (cfg.profile.reload_ms or 0.0) * cpu_hit) / 1000
            if cfg.shared_link and cpu_hit > 0:          # the reload waits its turn on the link
                start = max(now, self.link_free)
                self.link_free = start + cpu_hit * cfg.profile.reload_ms / 1000
                self.link_wait += start - now
                service += start - now
            if cfg.shared_prefill and uncached > 0:      # the prompt waits for the GPU to be free
                start = max(now, self.prefill_free)
                self.prefill_free = start + (cfg.profile.overhead_ms + cfg.profile.prefill_ms * uncached) / 1000
                self.prefill_wait += start - now
                service += start - now
            if cfg.pin == "ttl":
                self.recent_waits.append(now - item[3])
            if st.loaded_at > now and usable > 0:        # its prefetch is still copying in
                self.transfer_wait += st.loaded_at - now
                self.reload_late += 1
                service += st.loaded_at - now
            st.loaded_at, st.prefetch_tokens, st.prefetch_seq = 0.0, 0, -1
            before_decode = service - cfg.profile.decode_ms * completion / 1000   # only read when preempting
            self.tokens_prompt += prompt
            self.tokens_hit += usable
            self.tokens_cpu_hit += cpu_hit
            st.resident = usable + need
            if self.stepped:     # service is only the wait before the GPU can start: overhead, reload, transfer
                self.run_order += 1
                self.runs[st.idx] = _Run(st, max(1.0, float(uncached)), max(0.0, completion - 1.0), float(prompt),
                                         now + service, self.run_order, now)
                self.active[st.idx] = dict(item=item, start=now)
                continue
            st.attained += service
            self.busy.append((now, service))
            self.active[st.idx] = dict(item=item, start=now, service=service, before_decode=before_decode,
                                       prompt=prompt, usable=usable, completion=completion,
                                       busy=len(self.busy) - 1, seq=self._push(now + service, "finish", st))

    def _plan(self, item, now: float):
        """Let the planner pick among the policy's best few ready requests; the rest go back in line."""
        cands = [item]
        while self.ready and len(cands) < self.planner.candidates:
            nxt = heapq.heappop(self.ready)
            if self._lost(nxt, now):
                heapq.heappush(self.demoted, (nxt[3], nxt[1], nxt))
            else:
                cands.append(nxt)
        choice = self.planner.choose(self, now, cands) if len(cands) > 1 else item
        for c in cands:
            if c is not choice:
                heapq.heappush(self.ready, c)
        return choice

    def _preempt_for(self, item, short: float, now: float) -> bool:
        """Free `short` tokens for `item` by preempting running requests the policy ranks below
        it, lowest first: turns it judges lost, then by its own key. Each victim keeps what it
        has computed (its prompt and the output so far) as an evictable prefix and goes back in
        line with its original priority, as vLLM keeps a preempted request's blocks cached.
        Returns False, preempting nothing, if that cannot free enough."""
        if self._lost(item, now):
            return False
        below = [(not self._lost(a["item"], now), a["item"]) for a in self.active.values()
                 if self._lost(a["item"], now) or a["item"][:2] > item[:2]]
        below.sort(reverse=True)
        below.sort(key=lambda x: x[0])                    # lost first, then lowest priority first
        free = sum(v.resident for v in self.idle.values())
        victims = []
        for _, v in below:
            if free >= short:
                break
            victims.append(v)
            free += self.states[v[2]].resident
        if free < short:
            return False
        for v in victims:
            self._preempt(self.states[v[2]], now)
        return True

    def _preempt(self, st: _State, now: float) -> None:
        a = self.active.pop(st.idx)
        p = self.cfg.profile
        elapsed = now - a["start"]
        if elapsed < a["before_decode"]:                  # still reading its prompt
            done = elapsed / a["before_decode"] if a["before_decode"] > 0 else 1.0
            computed, generated = a["usable"] + int(done * (a["prompt"] - a["usable"])), 0
        else:
            computed = a["prompt"]
            generated = min(a["completion"], int((elapsed - a["before_decode"]) * 1000 / p.decode_ms))
        keep = min(computed + generated, st.resident)
        self.used -= st.resident - keep
        st.resident = keep
        st.attained -= a["service"] - elapsed
        self.busy[a["busy"]] = (a["start"], elapsed)
        st.resume = (a["prompt"] + generated, a["prompt"] + generated, a["completion"] - generated)
        st.idle_since = now
        self.idle[st.idx] = st
        self.running -= 1
        self.preemptions += 1
        heapq.heappush(self.ready, a["item"])

    def _on_finish(self, st: _State, now: float) -> None:
        self.running -= 1
        self.active.pop(st.idx, None)
        st.resume = None
        r = st.s.reqs[st.i]
        if r.last_in_turn:
            budget = st.deadline - st.turn_arrival
            latency = now - st.turn_arrival
            z = st.s.z[r.turn]
            self.turns.append(TurnResult(st.turn_arrival, latency, budget, z, latency > budget, z <= budget))
            if self.trace is not None:
                self.trace.append((now, "turn_done", st.idx, dict(late=latency > budget)))
        st.cat, st.idle_since = r.cat if not r.last_in_turn else "__none__", now
        st.pred = -1.0 if r.last_in_turn else r.pred_stall    # a finished turn is known to be over: the table covers it
        self.idle[st.idx] = st
        if self.cfg.cpu_tokens < math.inf:
            self._cpu_store(st, st.resident, now)
        if self.cfg.pin == "ttl" and r.gap is not None and r.cat != "__none__":
            st.pin_until = now + self._ttl(st, r.cat)
        st.i += 1
        if self.cfg.offload_after_s is not None:
            self._offload(st, r, now)
        if r.gap is None:
            st.next_use = math.inf
            if self.cfg.closed is not None and self.pending:
                self._push(now, "ready", self.states[self.pending.pop()])
            return
        st.next_use = now + r.gap
        self._push(st.next_use, "ready", st)

    def _cpu_store(self, st: _State, tokens: float, now: float) -> None:
        """Write-through: the session's prefix is in the CPU tier; least recently stored copies shrink to fit."""
        cap = self.cfg.cpu_tokens
        tokens = min(tokens, cap)
        self.cpu_used += tokens - st.cpu
        st.cpu, st.cpu_touch = tokens, now
        while self.cpu_used > cap:
            v = min((x for x in self.states if x.cpu > 0 and x is not st), key=lambda x: x.cpu_touch)
            cut = min(v.cpu, self.cpu_used - cap)
            v.cpu -= cut
            self.cpu_used -= cut

    def _ttl(self, st: _State, cat: str) -> float:
        """Continuum's time-to-live for a cache paused on a tool call of category `cat`."""
        cfg = self.cfg
        gaps = self.cheap.gaps.get(cat) or self.cheap.gaps.get("Other") or []
        if not gaps:
            return 0.0
        queueing = sum(self.recent_waits) / len(self.recent_waits) if self.recent_waits else 0.0
        p = cfg.profile                                  # what losing the cache costs: reload it, or recompute it
        if p.reload_ms is not None:
            restore = st.resident * p.reload_ms / 1000
        elif p.step_ms is not None:                      # the step engine's prompt cost (its prefill_ms is unused, 0)
            restore = call_time(p, st.resident, st.resident, 0) - p.overhead_ms / 1000
        else:
            restore = st.resident * p.prefill_ms / 1000
        n = len(gaps)
        best, best_tau = 0.0, 0.0                       # tau = 0: no pin
        for k in range(min(n, 64)):                      # candidate taus at quantiles of past durations
            i = (k + 1) * n // min(n, 64) - 1
            tau = gaps[i]
            value = (i + 1) / n * (queueing + restore) - tau
            if value > best:
                best, best_tau = value, tau
        return best_tau

    def _offload(self, st: _State, r: Req, now: float) -> None:
        """Move the cache to CPU if the coming gap is predicted to be long, and time its prefetch."""
        cfg = self.cfg
        predicted = math.inf
        if r.gap is not None:
            predicted = r.gap
            if cfg.gap_error > 0:
                rng = random.Random(f"{cfg.seed}:gap:{st.s.sid}:{st.i}")
                z = rng.gauss(0, 1)                      # drawn first: gap_spread 0 gives the earlier draws
                sigma = cfg.gap_error * (math.exp(rng.gauss(0, cfg.gap_spread)) if cfg.gap_spread else 1.0)
                predicted *= math.exp(sigma * z)
                stated = sigma * (math.exp(rng.gauss(0, cfg.gap_stated_noise)) if cfg.gap_stated_noise else 1.0)
                if cfg.gap_gate is not None and stated > cfg.gap_gate:
                    self.gated += 1
                    return
        if predicted < cfg.offload_after_s or st.resident <= 0:
            return
        tokens = st.resident
        self.idle.pop(st.idx, None)
        self.used -= tokens
        self.tokens_offloaded += tokens
        st.resident = 0
        if predicted < math.inf:
            transfer = tokens * cfg.profile.reload_ms / 1000
            st.prefetch_tokens = tokens
            st.prefetch_seq = self._push(max(now, now + predicted - transfer - cfg.prefetch_margin_s), "prefetch", st)

    def _on_prefetch(self, st: _State, now: float) -> None:
        """Copy an offloaded cache back if the GPU has the room, without evicting anyone."""
        tokens = st.prefetch_tokens
        if self.cfg.cpu_tokens < math.inf:
            tokens = min(tokens, st.cpu)                 # the CPU tier may have cut its copy since
        if st.idx in self.active or st.resident > 0 or tokens <= 0 or self.cfg.kv_tokens - self.used < tokens:
            return
        start = now
        if self.cfg.shared_link:
            start = max(now, self.link_free)
            self.link_free = start + tokens * self.cfg.profile.reload_ms / 1000
        self.used += tokens
        st.resident = tokens
        st.loaded_at = start + tokens * self.cfg.profile.reload_ms / 1000
        st.prefetch_tokens = 0
        st.idle_since = now
        self.idle[st.idx] = st
        self.prefetches += 1

    def utilization(self, a: float, b: float) -> float:
        """Busy share of the slots for requests starting in [a, b)."""
        return sum(d for t, d in self.busy if a <= t < b) / (self.cfg.slots * (b - a))


def summarize(sim: Simulator, horizon: float | None = None) -> dict:
    """Deadline attainment over turns that could meet their deadline with no contention. With a
    `horizon`, only turns arriving in its middle 80%, leaving out ramp-up and drain."""
    t = sim.turns if horizon is None else [x for x in sim.turns if 0.1 * horizon <= x.arrival < 0.9 * horizon]
    feas = [x for x in t if x.feasible]
    lat = sorted(x.latency for x in t)
    out = {
        "turns": len(t),
        "feasible_turns": len(feas),
        "attainment": sum(not x.missed for x in feas) / len(feas) if feas else None,
        "attainment_all": sum(not x.missed for x in t) / len(t) if t else None,
        "mean_latency": sum(lat) / len(lat) if lat else None,
        "p95_latency": lat[int(0.95 * len(lat))] if lat else None,
        "p99_latency": lat[int(0.99 * len(lat))] if lat else None,
        "mean_slowdown": sum(x.latency / x.z for x in t if x.z > 0) / sum(1 for x in t if x.z > 0)
        if any(x.z > 0 for x in t) else None,
        "hit_rate": sim.tokens_hit / sim.tokens_prompt if sim.tokens_prompt else None,
        "tokens_evicted": sim.tokens_evicted,
        "preemptions": sim.preemptions,
        "tokens_offloaded": sim.tokens_offloaded,
        "prefetches": sim.prefetches,
        "transfer_wait_s": sim.transfer_wait,
        "link_wait_s": sim.link_wait,
        "prefill_wait_s": sim.prefill_wait,
        "gated": sim.gated,
        "pred_missing": sim.pred_missing,
        "backfills": sim.backfills,
        "reload_late": sim.reload_late,
        "cpu_hit_rate": sim.tokens_cpu_hit / sim.tokens_prompt if sim.tokens_prompt else None,
        "pinned_evicted": sim.pinned_evicted,
    }
    if horizon is not None:
        out["utilization"] = sim.utilization(0.1 * horizon, 0.9 * horizon)
    return out
