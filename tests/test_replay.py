"""Replay simulator against small cases whose answers can be worked out by hand."""

import math

import pytest

from analysis.replay.sim import (POLICIES, Cheap, Config, Profile, Req, Session, Simulator, _annotate, build_sessions,
                                 call_time, estimate_remaining, estimate_windowed, reply_time, step_bucket, summarize)

# 1 ms per prompt token, 10 ms per output token: easy arithmetic in seconds
PROFILE = Profile(decode_ms=10.0, prefill_ms=1.0)


def raw_req(prompt, completion=100, lcp=0, user=False, gap=None, cat="__none__", append=True):
    return {"prompt": prompt, "lcp": lcp, "completion": completion, "user": user, "append": append,
            "cat": cat, "gap": gap}


def raw_session(sid, start_s, reqs):
    return {"sid": sid, "start": int(start_s * 1000), "requests": reqs}


def run(raw, profile=PROFILE, cheap=None, **kw):
    cfg = Config(slots=kw.pop("slots", 1), kv_tokens=kw.pop("kv_tokens", math.inf), profile=profile, **kw)
    return Simulator(build_sessions(raw, profile), cfg, cheap).run()


def single(sid, start, prompt=1000, completion=100):
    return raw_session(sid, start, [raw_req(prompt, completion, user=True)])


def test_single_request_service_time():
    sim = run([single("a", 0)])
    assert sim.turns[0].latency == pytest.approx(1.0 + 1.0)   # 1000 * 1 ms + 100 * 10 ms


def test_fcfs_queues_on_one_slot():
    sim = run([single("a", 0), single("b", 0.5)])
    assert sorted(t.latency for t in sim.turns) == pytest.approx([2.0, 3.5])


def test_second_slot_removes_the_queue():
    sim = run([single("a", 0), single("b", 0.5)], slots=2)
    assert [t.latency for t in sim.turns] == pytest.approx([2.0, 2.0])


def two_step(sid, start, gap=5.0, prompt2=1100, lcp=1000):
    return raw_session(sid, start, [
        raw_req(1000, 100, user=True, gap=int(gap * 1000), cat="Read"),
        raw_req(prompt2, 100, lcp=lcp, gap=None),
    ])


def test_resident_prefix_covers_previous_prompt_and_output():
    # step 2's base = lcp 1000 + previous output 100 = its whole 1100-token prompt
    sim = run([two_step("a", 0)])
    assert sim.turns[0].latency == pytest.approx((1 + 1) + 5 + (0 + 1))
    assert sim.tokens_hit == 1100


def test_mutation_only_reuses_the_common_prefix():
    raw = [raw_session("a", 0, [
        raw_req(1000, 100, user=True, gap=0, cat="Read"),
        raw_req(1100, 100, lcp=400, append=False),
    ])]
    assert run(raw).turns[0].latency == pytest.approx(2 + (0.7 + 1))


def test_evicted_prefix_is_recomputed():
    # pool holds one session; b's request between a's two steps pushes a's prefix out
    raw = [two_step("a", 0, gap=5), single("b", 3, prompt=1000, completion=100)]
    sim = run(raw, kv_tokens=1100, slots=2)
    a = max(sim.turns, key=lambda t: t.latency)
    assert a.latency == pytest.approx(2 + 5 + (1.1 + 1))
    assert sim.tokens_evicted == 2200   # a's prefix for b, then b's for a's return


def test_cpu_tier_makes_the_reload_cheap():
    raw = [two_step("a", 0, gap=5), single("b", 3)]
    prof = Profile(decode_ms=10.0, prefill_ms=1.0, reload_ms=0.1)
    a = max(run(raw, profile=prof, kv_tokens=1100, slots=2).turns, key=lambda t: t.latency)
    assert a.latency == pytest.approx(2 + 5 + (0.11 + 1))


def test_lru_evicts_the_oldest_and_oracle_the_furthest_next_use():
    # b finishes first but returns soon (t=5); a returns at t=53. c needs 300 more tokens than
    # are free, shaved off the tail of the victim. LRU picks b, the one about to come back.
    raw = [
        raw_session("b", 0, [raw_req(1000, 100, user=True, gap=3_000, cat="Read"), raw_req(1100, 100, lcp=1000)]),
        raw_session("a", 1, [raw_req(1000, 100, user=True, gap=50_000, cat="Read"), raw_req(1100, 100, lcp=1000)]),
        raw_session("c", 3.5, [raw_req(1000, 100, user=True)]),
    ]
    b_turn = lambda sim: next(t for t in sim.turns if t.z == pytest.approx(6.0))
    assert b_turn(run(raw, kv_tokens=3000, slots=3, eviction="oracle")).latency == pytest.approx(6.0)
    assert b_turn(run(raw, kv_tokens=3000, slots=3, eviction="lru")).latency == pytest.approx(6.3)


def test_queued_session_is_scored_by_its_place_in_line():
    raw = [two_step("queued", 0), two_step("gap", 0), two_step("front", 0)]
    cheap = cheap_for(raw)
    cfg = Config(slots=2, kv_tokens=1e9, profile=PROFILE, eviction="oracle")
    sim = Simulator(build_sessions(raw, PROFILE), cfg, cheap)
    queued, in_gap, front = sim.states
    in_gap.next_use = 100.0
    ranks = {queued.idx: 40, front.idx: 0}
    assert sim._score(front, 10.0, ranks) < sim._score(queued, 10.0, ranks)
    assert sim._score(in_gap, 10.0, ranks) == pytest.approx(90.0)


def blocking_job():
    return [single("hog", 0, prompt=1000, completion=100), single("late", 0.1), single("urgent", 0.2)]


def budgets_for(raw, wanted):
    """Budgets indexed by each session's crc32 class, so a test can set per-session deadlines."""
    import zlib
    table = [math.inf] * 97
    for sid, b in wanted.items():
        table[zlib.crc32(f"0:{sid}:0".encode()) % 97] = b
    return tuple(table)


def test_edf_serves_the_nearer_deadline_first():
    raw = blocking_job()
    budgets = budgets_for(raw, {"hog": 100.0, "late": 100.0, "urgent": 3.9})
    assert sum(t.missed for t in run(raw, policy="fcfs", budgets=budgets).turns) == 1
    assert sum(t.missed for t in run(raw, policy="edf", budgets=budgets).turns) == 0


def chain(sid, start, n, gap_s=1.0):
    reqs = [raw_req(100, 100, user=i == 0, gap=None if i == n - 1 else int(gap_s * 1000), cat="Read", lcp=0, append=False)
            for i in range(n)]
    return raw_session(sid, start, reqs)


def cheap_for(raw):
    return Cheap(build_sessions(raw, PROFILE), PROFILE)


def test_oracle_laxity_sees_the_long_turn_that_edf_cannot():
    # "long" has the later deadline (EDF runs short first) but far more left to do, so its
    # laxity (8.5 s) is smaller than short's (14.1 s)
    raw = [single("hog", 0, prompt=0, completion=200), chain("long", 0.1, 6), chain("short", 0.2, 1)]
    budgets = budgets_for(raw, {"long": 20.0, "short": 15.0, "hog": 1000.0})
    edf = run(raw, policy="edf", budgets=budgets)
    oracle = run(raw, policy="llf_oracle", budgets=budgets, cheap=cheap_for(raw))
    long_z = 6 * 1.1 + 5
    assert [t for t in oracle.turns if t.z == pytest.approx(long_z)][0].latency < \
        [t for t in edf.turns if t.z == pytest.approx(long_z)][0].latency


def test_lost_turn_is_served_after_the_others():
    raw = [single("hog", 0), single("doomed", 0.1), single("fine", 0.2)]
    budgets = budgets_for(raw, {"doomed": 0.5, "fine": 50.0, "hog": 1000.0})
    # at t=2 the doomed turn's deadline has passed, so "fine" goes first despite a later deadline
    sim = run(raw, policy="edf", budgets=budgets)
    by_budget = {t.budget: t for t in sim.turns}
    assert by_budget[50.0].latency == pytest.approx(2 + 2 - 0.2)


def test_remaining_work_annotation_is_exact():
    reqs = [Req(1000, 0, 100, 2.0, "Read", "__start__", 0, 0, False),
            Req(1100, 1000, 100, 3.0, "Read", "Read", 1, 0, False),
            Req(1200, 1100, 100, 60.0, "__none__", "Read", 2, 0, True),
            Req(500, 0, 50, None, "__none__", "__none__", 0, 1, True)]
    z = _annotate(reqs, PROFILE)
    assert [r.rem_calls for r in reqs] == [3, 2, 1, 1]
    assert reqs[0].rem_service == pytest.approx(2 + 1.1 + 1.1)
    assert reqs[0].rem_gaps == pytest.approx(5) and reqs[2].rem_gaps == 0
    assert z == pytest.approx([2 + 1.1 + 1.1 + 5, 1.0])


def test_closed_loop_keeps_the_concurrency_limit():
    raw = [single("a", 100), single("b", 200), single("c", 300)]
    sim = run(raw, slots=4, closed=1)
    assert [t.latency for t in sim.turns] == pytest.approx([2.0, 2.0, 2.0])
    assert sim.busy[2][0] == pytest.approx(4.0)     # one after another, arrival times ignored


def test_every_request_is_served_when_memory_is_tight():
    # a prompt bigger than the pool still runs (clamped), and queues behind memory do not deadlock
    raw = [single("big", 0, prompt=5000), single("a", 0), single("b", 0)]
    sim = run(raw, kv_tokens=1500, slots=3)
    assert len(sim.turns) == 3 and sim.used <= 1500


def test_summarize_counts_only_feasible_turns():
    raw = [single("a", 0), single("b", 0)]
    budgets = budgets_for(raw, {"a": 1.0, "b": 10.0})   # a needs 2 s, so it can never make 1 s
    s = summarize(run(raw, budgets=budgets))
    assert s["feasible_turns"] == 1 and s["attainment"] == 1.0


def test_requests_of_a_turn_are_linked_and_the_last_has_no_successor():
    sess = build_sessions([chain("a", 0, 3), single("b", 1)], PROFILE)[0]
    assert sess.reqs[0].nxt is sess.reqs[1] and sess.reqs[1].nxt is sess.reqs[2]
    assert sess.reqs[2].nxt is None


def test_window_equals_the_oracle_once_it_reaches_the_end_of_the_turn():
    raw = [chain("long", 0, 6)]
    cheap, head = cheap_for(raw), build_sessions(raw, PROFILE)[0].reqs[0]
    exact = 6 * 1.1 + 5 * 1.0                       # six calls of 1.1 s and five 1 s gaps
    assert estimate_windowed(head, 6, cheap) == pytest.approx(exact)
    assert estimate_windowed(head, 100, cheap) == pytest.approx(exact)
    assert estimate_remaining(head, POLICIES["llf_oracle"], cheap, PROFILE) == pytest.approx(exact)


def test_window_knows_the_next_k_requests_and_guesses_the_rest():
    raw = [chain("long", 0, 6)]
    cheap, reqs = cheap_for(raw), build_sessions(raw, PROFILE)[0].reqs
    known = 2 * (1.1 + 1.0)                          # two calls and the gap after each
    tail = cheap.service + (cheap.remaining_calls(reqs[2]) - 1) * (cheap.service + cheap.gap)
    assert estimate_windowed(reqs[0], 2, cheap) == pytest.approx(known + tail)
    # one step of lookahead is the one request plus a guess for everything after it
    assert estimate_windowed(reqs[5], 1, cheap) == pytest.approx(1.1)   # last request: nothing to guess


def test_longer_windows_move_the_estimate_toward_the_truth():
    # a long turn the history underestimates: here each deeper window is no further from the truth
    # (not true of every turn: a guess can overshoot, then a deeper window corrects it)
    raw = [chain("long", 0, 12)] + [chain(f"s{i}", i, 2) for i in range(1, 20)]
    cheap, head = cheap_for(raw), build_sessions(raw, PROFILE)[0].reqs[0]
    truth = head.rem_service + head.rem_gaps
    errs = [abs(estimate_windowed(head, k, cheap) - truth) for k in (1, 2, 4, 8, 12)]
    assert all(b <= a + 1e-9 for a, b in zip(errs, errs[1:])) and errs[-1] == pytest.approx(0, abs=1e-9)


def test_deep_lookahead_schedules_like_the_oracle():
    raw = [single("hog", 0, prompt=0, completion=200), chain("long", 0.1, 6), chain("short", 0.2, 1)]
    budgets = budgets_for(raw, {"long": 20.0, "short": 15.0, "hog": 1000.0})
    lat = lambda pol: sorted(t.latency for t in run(raw, policy=pol, budgets=budgets, cheap=cheap_for(raw)).turns)
    assert lat("llf_la8") == pytest.approx(lat("llf_oracle"))
    assert lat("srpt_la8") == pytest.approx(lat("srpt_oracle"))


def test_summarize_reports_tail_latency_and_slowdown():
    s = summarize(run([single("a", 0), single("b", 0)]))
    assert s["p99_latency"] == pytest.approx(4.0)    # b waits behind a: 2 s + 2 s
    assert s["mean_slowdown"] == pytest.approx((1.0 + 2.0) / 2)   # latency / no-contention duration


def test_pure_srpt_ignores_deadlines_that_the_deadline_policy_gives_up_on():
    # at t=2 "doomed" (0.2 s of work) can no longer make its deadline and "fine" needs 6 s. The
    # deadline-aware SRPT serves fine first; pure SRPT serves the shorter job, doomed, first.
    raw = [single("hog", 0), single("doomed", 0.1, prompt=100, completion=10), single("fine", 0.2, prompt=1000, completion=500)]
    budgets = budgets_for(raw, {"hog": 1000.0, "doomed": 0.5, "fine": 50.0})
    history = cheap_for([chain("past", 0, 3)])      # the history table needs some tool gaps to average
    doomed = lambda pol: next(t for t in run(raw, policy=pol, budgets=budgets, cheap=history).turns if t.budget == 0.5)
    assert doomed("psrpt_oracle").latency == pytest.approx(2 + 0.2 - 0.1)
    assert doomed("srpt_oracle").latency == pytest.approx(2 + 6 + 0.2 - 0.1)


def test_pure_srpt_has_cheap_oracle_and_depth_variants():
    assert {"psrpt_cheap", "psrpt_oracle", "psrpt_la1", "psrpt_la8"} <= set(POLICIES)
    assert all(POLICIES[p].pure for p in ("psrpt_cheap", "psrpt_oracle", "psrpt_la4")) and not POLICIES["srpt_oracle"].pure


def two_turns(gap_s):
    return [raw_session("a", 0, [raw_req(1000, 100, user=True, gap=int(gap_s * 1000)), raw_req(1000, 100, user=True)])]


@pytest.mark.parametrize("spec, pause", [("recorded", 100), ("fixed:5", 5), ("scale:0.5", 50), ("fixed:7200", 3600)])
def test_reply_time_sets_the_pause_before_the_next_turn(spec, pause):
    sessions = build_sessions(two_turns(100), PROFILE, reply=reply_time(spec))
    sim = Simulator(sessions, Config(slots=1, kv_tokens=math.inf, profile=PROFILE)).run()
    assert sim.turns[1].arrival == pytest.approx(2 + pause)   # the 3600 s cap still applies


def test_drawn_reply_times_repeat_and_match_their_distribution():
    exp, logn = reply_time("exp:30"), reply_time("lognormal:60,1.5")
    assert exp("s1", 1, 0) == exp("s1", 1, 0) and exp("s1", 1, 0) != exp("s1", 2, 0)
    draws = sorted(exp(f"s{i}", 1, 0) for i in range(4000))
    assert sum(draws) / len(draws) == pytest.approx(30, rel=0.06)
    assert sorted(logn(f"s{i}", 1, 0) for i in range(4000))[2000] == pytest.approx(60, rel=0.1)


def test_unknown_reply_time_is_refused():
    with pytest.raises(ValueError):
        reply_time("gamma:2")


def test_session_unit_puts_the_whole_session_under_one_deadline():
    # two turns, 5 s apart: as sessions they are one unit whose time includes the pause. The second
    # request reuses the first one's 100 output tokens, so it prefills 900 of its 1000.
    sessions = build_sessions(two_turns(100), PROFILE, reply=reply_time("fixed:5"), unit="session")
    assert [len(s.z) for s in sessions] == [1] and sessions[0].z[0] == pytest.approx(2 + 5 + 1.9)
    assert [r.step for r in sessions[0].reqs] == [0, 1] and sessions[0].reqs[0].rem_calls == 2
    sim = Simulator(sessions, Config(slots=1, kv_tokens=math.inf, profile=PROFILE)).run()
    assert [t.latency for t in sim.turns] == pytest.approx([2 + 5 + 1.9])


def test_turn_unit_still_splits_at_user_messages():
    sessions = build_sessions(two_turns(100), PROFILE, reply=reply_time("fixed:5"))
    assert sessions[0].z == pytest.approx([2, 1.9])


def test_late_steps_share_a_bucket_per_doubling():
    assert [step_bucket(s) for s in (0, 11, 12, 23, 24, 47, 48, 500)] == [0, 11, 12, 12, 13, 13, 14, 17]


def preempt_case():
    # A starts at 0 (1000-token prompt: 1 s prefill, then 1 s decode); B arrives at 0.5 needing as much,
    # in a 2000-token pool that cannot hold both. B's deadline is tight, A's loose.
    raw = [single("A", 0), single("B", 0.5)]
    return raw, budgets_for(raw, {"A": 100.0, "B": 3.0})


def test_without_preemption_the_urgent_request_waits():
    raw, budgets = preempt_case()
    sim = run(raw, slots=2, kv_tokens=2000, policy="edf", budgets=budgets)
    by_budget = {t.budget: t for t in sim.turns}
    assert by_budget[3.0].latency == pytest.approx(2 - 0.5 + 2) and by_budget[3.0].missed
    assert sim.preemptions == 0


def test_priority_preemption_runs_the_urgent_request_and_resumes_the_victim():
    raw, budgets = preempt_case()
    sim = run(raw, slots=2, kv_tokens=2000, policy="edf", budgets=budgets, preempt="priority")
    by_budget = {t.budget: t for t in sim.turns}
    # A is halfway through its prompt at 0.5: it keeps 500 computed tokens, B runs 0.5-2.5, then A
    # resumes with 500 tokens left to read (0.5 s) and its whole output (1 s): done at 4.0
    assert sim.preemptions == 1
    assert by_budget[3.0].latency == pytest.approx(2.0) and not by_budget[3.0].missed
    assert by_budget[100.0].latency == pytest.approx(4.0)
    assert sim.running == 0 and not sim.active


def test_a_less_urgent_request_never_preempts():
    raw = [single("A", 0), single("B", 0.5)]
    budgets = budgets_for(raw, {"A": 3.0, "B": 100.0})     # now the running one is the urgent one
    sim = run(raw, slots=2, kv_tokens=2000, policy="edf", budgets=budgets, preempt="priority")
    assert sim.preemptions == 0
    assert sorted(t.latency for t in sim.turns) == pytest.approx([2.0, 3.5])


def test_preempted_in_decode_keeps_its_output_so_far():
    # A decodes from 1 s; B (urgent) arrives at 1.5, when A has 50 of its 100 output tokens
    raw = [single("A", 0), single("B", 1.5)]
    budgets = budgets_for(raw, {"A": 100.0, "B": 3.0})
    sim = run(raw, slots=2, kv_tokens=2000, policy="edf", budgets=budgets, preempt="priority")
    by_budget = {t.budget: t for t in sim.turns}
    # A keeps 1050 tokens; B needs 1100 of the 950 free, so 150 of A's go. A resumes at 3.5 with
    # 900 of its 1050-token prompt cached: 0.15 s prefill + 0.5 s for its last 50 tokens
    assert by_budget[100.0].latency == pytest.approx(3.5 + 0.15 + 0.5)


def pred_case():
    raw = [chain("long", 0.1, 6), chain("short", 0.2, 1), single("hog", 0, prompt=0, completion=200)]
    return raw, budgets_for(raw, {"long": 20.0, "short": 15.0, "hog": 1000.0})


def test_predicted_remaining_with_no_error_matches_the_oracle():
    raw, budgets = pred_case()
    cheap = cheap_for(raw)
    oracle = run(raw, policy="llf_oracle", budgets=budgets, cheap=cheap)
    pred = run(raw, policy="llf_pred", budgets=budgets, cheap=cheap, pred_error=0.0)
    assert [t.latency for t in pred.turns] == pytest.approx([t.latency for t in oracle.turns])


def test_a_gate_that_trusts_nothing_is_exactly_edf():
    raw, budgets = pred_case()
    edf = run(raw, policy="edf", budgets=budgets)
    gated = run(raw, policy="llf_pred", budgets=budgets, pred_error=0.5, pred_gate=0.0)
    assert [t.latency for t in gated.turns] == [t.latency for t in edf.turns]


def test_predicted_remaining_is_repeatable_and_noisy():
    raw, budgets = pred_case()
    a = run(raw, policy="srpt_pred", budgets=budgets, pred_error=0.8, seed=1)
    b = run(raw, policy="srpt_pred", budgets=budgets, pred_error=0.8, seed=1)
    assert [t.latency for t in a.turns] == [t.latency for t in b.turns]


CPU = Profile(decode_ms=10.0, prefill_ms=1.0, reload_ms=0.5)    # 1100 tokens reload in 0.55 s


def gap_session(gap_s=50):
    # 2 s call, a long tool, then a call whose whole prompt is the first one's prompt and output
    return raw_session("X", 0, [raw_req(1000, 100, user=True, gap=int(gap_s * 1000), cat="Read"), raw_req(1100, 100, lcp=1000)])


def test_offload_and_prefetch_in_time_cost_nothing():
    sim = run([gap_session()], profile=CPU, offload_after_s=10)
    # 1100 tokens over the tool gap, then the final 1200 when the session ends (no return predicted)
    assert sim.tokens_offloaded == 1100 + 1200 and sim.prefetches == 1 and sim.transfer_wait == 0
    assert sim.turns[0].latency == pytest.approx(2 + 50 + 1)


def test_a_late_prefetch_makes_the_call_wait_for_the_rest_of_the_copy():
    # a negative margin starts the copy 0.55 - 0.3 s before the tool returns: 0.3 s still to go
    sim = run([gap_session()], profile=CPU, offload_after_s=10, prefetch_margin_s=-0.3)
    assert sim.transfer_wait == pytest.approx(0.3)
    assert sim.turns[0].latency == pytest.approx(2 + 50 + 0.3 + 1)


def test_offload_frees_memory_that_a_newcomer_would_otherwise_evict():
    raw = [gap_session(), single("Y", 10, prompt=1000, completion=100)]
    reactive = run(raw, profile=CPU, kv_tokens=1500, slots=2)
    predictive = run(raw, profile=CPU, kv_tokens=1500, slots=2, offload_after_s=10)
    assert reactive.tokens_evicted > 0 and predictive.tokens_evicted == 0


def test_short_gaps_stay_on_the_gpu():
    sim = run([gap_session(gap_s=5)], profile=CPU, offload_after_s=10)
    assert sim.tokens_offloaded == 1200 and sim.prefetches == 0        # only the cache left at the end
    assert sim.turns[0].latency == pytest.approx(2 + 5 + 1)


def test_offload_needs_a_cpu_tier():
    with pytest.raises(ValueError):
        run([gap_session()], offload_after_s=10)


def two_returning(gap_s=50):
    return [raw_session(sid, 0, [raw_req(1000, 100, user=True, gap=int(gap_s * 1000), cat="Read"),
                                 raw_req(1100, 100, lcp=1000)]) for sid in ("X", "Y")]


def test_shared_link_makes_simultaneous_reloads_queue():
    # both caches go to CPU over the 50 s tool call and are reloaded on demand (the prefetch is set too
    # late to help): each reload is 0.55 s, and on one link the second waits for the first
    kw = dict(profile=CPU, slots=2, offload_after_s=10, prefetch_margin_s=-100)
    apart = run(two_returning(), **kw)
    shared = run(two_returning(), shared_link=True, **kw)
    assert sorted(t.latency for t in apart.turns) == pytest.approx([53.55, 53.55])
    assert sorted(t.latency for t in shared.turns) == pytest.approx([53.55, 54.1])
    assert shared.link_wait == pytest.approx(0.55)


def test_a_full_cpu_tier_keeps_only_part_of_a_prefix():
    # 1500 tokens of CPU for two 1100-token prefixes: the first stored loses 700, recomputed at 1 ms each
    sim = run(two_returning(), profile=CPU, slots=2, offload_after_s=10, prefetch_margin_s=-100, cpu_tokens=1500)
    assert sorted(t.latency for t in sim.turns) == pytest.approx([53.55, 2 + 50 + 0.2 + 0.7 + 1])
    assert sim.cpu_used <= 1500


def pin_case():
    # X pauses for a 1 s tool at t=2; W ends at 2.1; Y arrives at 2.5 needing 1000 more tokens than are free.
    # LRU cuts X (idle longest), which then recomputes 1000 tokens (1 s) when its tool returns at 3.
    return [raw_session("X", 0, [raw_req(1000, 100, user=True, gap=1000, cat="Read"), raw_req(1100, 100, lcp=1000)]),
            raw_session("W", 0.1, [raw_req(1000, 100, user=True)]),
            raw_session("Y", 2.5, [raw_req(1000, 100, user=True)])]


def x_latency(sim):
    return next(t.latency for t in sim.turns if t.z == pytest.approx(4.0))


def test_continuum_pin_keeps_a_cache_through_its_tool_call():
    raw = pin_case()
    lru = run(raw, kv_tokens=2300, slots=2)
    # TTL: one past Read gap of 1 s; restoring 1100 tokens costs 1.1 s > 1 s, so the cache is pinned for 1 s
    pinned = run(raw, kv_tokens=2300, slots=2, pin="ttl", cheap=cheap_for(raw))
    assert x_latency(lru) == pytest.approx(2 + 1 + 1.0 + 1)
    assert x_latency(pinned) == pytest.approx(2 + 1 + 1)
    assert pinned.pinned_evicted == 0


def test_continuum_ttl_is_zero_when_restoring_is_cheaper_than_waiting():
    raw = pin_case()
    raw[0]["requests"][0]["gap"] = 5000                  # a 5 s tool costs more to wait for than 1.1 s of prefill
    sim = run(raw, kv_tokens=2300, slots=2, pin="ttl", cheap=cheap_for(raw))
    assert x_latency_gap(sim, 5) == pytest.approx(2 + 5 + 1.0 + 1)


def x_latency_gap(sim, gap):
    return next(t.latency for t in sim.turns if t.z == pytest.approx(2 + gap + 1))


def test_cachewise_evicts_a_session_waiting_on_its_user_before_one_in_a_tool_call():
    raw = pin_case()
    sim = run(raw, kv_tokens=2300, slots=2, eviction="cachewise", cheap=cheap_for(raw))
    assert x_latency(sim) == pytest.approx(2 + 1 + 1)


def test_fewest_tokens_first():
    # one slot busy until 1 s; A (1000-token prompt) and B (100) wait: B goes first under "fewest"
    raw = [single("hog", 0, prompt=0, completion=100), single("A", 0.2, prompt=1000, completion=100),
           single("B", 0.4, prompt=100, completion=100)]
    fcfs = run(raw, slots=1)
    fewest = run(raw, slots=1, policy="fewest")
    a, b = 1000 * 0.001 + 1.0, 100 * 0.001 + 1.0
    assert sorted(t.latency for t in fcfs.turns) == pytest.approx(sorted([1.0, 1 + a - 0.2, 1 + a + b - 0.4]))
    assert sorted(t.latency for t in fewest.turns) == pytest.approx(sorted([1.0, 1 + b - 0.4, 1 + b + a - 0.2]))


def test_shared_prefill_queues_prompts_on_one_gpu():
    """Two cold 1000-token prompts arriving together, two slots: with shared prefill the second waits
    for the first's prompt (1 s), decode still overlaps; off, both run in parallel as before."""
    from analysis.replay.sim import Config, Profile, Simulator, build_sessions
    prof = Profile(decode_ms=10.0, prefill_ms=1.0)
    raw = [{"sid": s, "start": 0.0, "requests": [{"prompt": 1000, "lcp": 0, "completion": 10, "append": False,
                                                    "user": True, "cat": "__none__", "gap": None}]} for s in "ab"]
    sessions = build_sessions(raw, prof, unit="session")
    ends = {}
    for shared in (False, True):
        cfg = Config(slots=2, kv_tokens=1e6, profile=prof, policy="fcfs", deadline_mode="proportional",
                     slack=100.0, shared_prefill=shared)
        sim = Simulator(sessions, cfg).run()
        ends[shared] = sorted(t.latency for t in sim.turns)
        assert sim.prefill_wait == (1.0 if shared else 0.0)
    assert ends[False] == pytest.approx([1.1, 1.1])
    assert ends[True] == pytest.approx([1.1, 2.1])


def test_burst_squeezes_starts_toward_the_window_start():
    """Window 600 s, burst 4: a start at 500 s moves to 125 s, one at 700 s to 625 s; burst 1 keeps both."""
    from analysis.replay.sim import Config, Profile, Simulator, arrival_time, build_sessions
    prof = Profile(decode_ms=10.0, prefill_ms=1.0)
    raw = [{"sid": s, "start": t, "requests": [{"prompt": 100, "lcp": 0, "completion": 10, "append": False,
                                                 "user": True, "cat": "__none__", "gap": None}]}
           for s, t in (("a", 0.0), ("b", 500e3), ("c", 700e3))]   # ms
    sessions = build_sessions(raw, prof, unit="session")
    for burst, want in ((1.0, [0.0, 500.0, 700.0]), (4.0, [0.0, 125.0, 625.0])):
        cfg = Config(slots=4, kv_tokens=1e6, profile=prof, deadline_mode="proportional", slack=10.0,
                     burst=burst, burst_window_s=600.0)
        assert [arrival_time(s.arrival, cfg) for s in sessions] == pytest.approx(want)
        sim = Simulator(sessions, cfg).run()
        assert sorted(t.arrival for t in sim.turns) == pytest.approx(want)
    with pytest.raises(ValueError):
        arrival_time(1.0, Config(slots=1, kv_tokens=1e6, profile=prof, burst=0.5))


def test_peak_sizing_puts_the_busiest_hour_at_the_target():
    """Ten sessions in the first trace hour and one in each of the next nine, 1000 s alone each: sized for the
    peak, the busiest hour (each session's work spread over the 1000 s it runs, counted second by second)
    is at the target, never over it; sized for the mean, that hour is overloaded."""
    np = pytest.importorskip("numpy")
    from analysis.replay.burst_eval import find_compress_peak
    from analysis.replay.run_gate import find_compress
    prof = Profile(decode_ms=10.0, prefill_ms=0.0)
    starts = [i * 300e3 for i in range(10)] + [3600e3 * h + 1e3 for h in range(1, 10)]
    raw = [{"sid": f"s{i}", "start": t, "requests": [{"prompt": 0, "lcp": 0, "completion": 100_000, "append": False,
                                                   "user": True, "cat": "__none__", "gap": None}]}
           for i, t in enumerate(starts)]
    sessions = build_sessions(raw, prof, unit="session")

    def peak(c):                     # slots=1: work = time alone; busy seconds per hour, second by second
        busy = np.zeros(int(max(s.arrival for s in sessions) / c) + 3000)
        for s in sessions:
            a = int(round(s.arrival / c))
            busy[a:a + 1000] += 1.0
        return max(busy[h:h + 3600].sum() for h in range(0, len(busy), 3600)) / 3600

    c, _ = find_compress_peak(sessions, prof, slots=1, target=0.6)
    assert peak(c) <= 0.6 + 0.01 and peak(c) > 0.5
    cm, _ = find_compress(sessions, slots=1, target=0.6)
    assert peak(cm) > 1.0


def test_copilot_record_orders_calls_by_start_and_reads_gaps_and_tools():
    """A call's timestamp is its end: start = timestamp - duration. The prefix is the cached count, capped at the
    previous prompt + completion; the gap runs to the next start; cat is the slowest tool in that gap."""
    from collections import Counter
    from analysis.replay.extract_copilot import session_record

    def call(end, dur, prompt, cached, completion, who):
        return {"timestamp": end, "duration_ms": dur, "initiator_type": who, "model": "Model A",
                "tokens": {"prompt": prompt, "completion": completion, "cached": cached}}
    s = {"session_id": "x", "turns": [{
        "llm_calls": [call("2026-06-02T10:00:05.000Z", 5000, 1000, 900, 50, "user"),
                      call("2026-06-02T10:00:10.000Z", 4000, 1200, 5000, 30, "agent")],
        "tool_batches": [{"timestamp": "2026-06-02T10:00:05.100Z", "duration_ms": 800, "function_calls": [
            {"name": "get_file", "duration_ms": 100}, {"name": "run_in_terminal", "duration_ms": 700}]}]}]}
    rec = session_record(s, Counter())
    a, b = rec["requests"]
    assert rec["start"] == a["start"] and b["start"] - a["start"] == 6000
    assert a["lcp"] == 0 and b["lcp"] == 1050            # capped at 1000 + 50, not the 5000 cached
    assert a["gap"] == 1000 and b["gap"] is None
    assert a["cat"] == "run_in_terminal" and a["n_tools"] == 2 and b["cat"] == "__none__"
    assert a["user"] and not b["user"]


STEP = Profile(decode_ms=0.0, prefill_ms=0.0, step_ms=10.0, step_prefill_ms=0.01, step_seq_ms=1.0, step_kv_ms=0.5,
               step_tokens=1000)


def one_call(sid, start_ms, prompt, completion):
    return {"sid": sid, "start": start_ms, "requests": [{"prompt": prompt, "lcp": 0, "completion": completion,
                                                        "append": False, "user": True, "cat": "__none__", "gap": None}]}


def test_step_engine_alone_matches_time_alone():
    """Alone, a call takes its time-alone: 2.5 prompt steps of 20 ms, then 10 decode steps of 10 + 1 + 0.5 x KV."""
    from analysis.replay.sim import call_time
    sessions = build_sessions([one_call("a", 0.0, 2500, 11)], STEP, unit="session")
    want = (2.5 * 10 + 0.01 * 2500 + 10 * 11 + 0.5 * 10 * (2500 + 5) / 1000) / 1000
    assert call_time(STEP, 2500, 2500, 11) == pytest.approx(want)
    assert sessions[0].z[0] == pytest.approx(want)
    sim = Simulator(sessions, Config(slots=4, kv_tokens=1e6, profile=STEP, deadline_mode="proportional", slack=2.0)).run()
    assert sim.turns[0].latency == pytest.approx(want)


def test_step_engine_tracks_a_step_by_step_reference():
    """Four overlapping calls: the engine's fluid rates against a plain loop over vLLM-style steps (decoders one
    token each, then prompt chunks oldest first, at most step_tokens a step). They differ by a few steps at most."""
    calls = [(0.0, 300, 20), (50.0, 2500, 5), (100.0, 4000, 30), (120.0, 800, 12)]      # start ms, prompt, output
    sessions = build_sessions([one_call(f"s{i}", *c) for i, c in enumerate(calls)], STEP, unit="session")
    sim = Simulator(sessions, Config(slots=8, kv_tokens=1e6, profile=STEP, deadline_mode="proportional",
                                     slack=10.0)).run()
    got = sorted(t.latency for t in sim.turns)

    t, live, done = 0.0, [], []
    pending = sorted(([s / 1000, p, c, p, 0] for s, p, c in calls), key=lambda x: x[0])   # arrival, pre, out, ctx, made
    while pending or live:
        while pending and pending[0][0] <= t:
            live.append(pending.pop(0))
        if not live:
            t = pending[0][0]
            continue
        dec = [x for x in live if x[1] <= 0]
        left, chunk = 1000 - len(dec), []
        for x in [x for x in live if x[1] > 0]:
            g = min(x[1], left)
            if g > 0:
                chunk.append((x, g))
                left -= g
        t += (10 + 0.01 * sum(g for _, g in chunk) + 1.0 * len(dec) + 0.5 * sum(x[3] for x in dec) / 1000) / 1000
        for x in dec:
            x[4] += 1
            x[3] += 1
        for x, g in chunk:
            x[1] -= g
            if x[1] <= 0:
                x[4] += 1                     # the first output token comes with the last chunk
        for x in [x for x in live if x[4] >= x[2]]:
            live.remove(x)
            done.append(t - x[0])
    assert got == pytest.approx(sorted(done), abs=0.06)
    alone = sorted(s.z[0] for s in sessions)
    assert all(g > a for g, a in zip(got, alone))        # sharing the steps slows everyone down


def test_step_engine_rejects_what_it_does_not_model():
    sessions = build_sessions([one_call("a", 0.0, 100, 5)], STEP, unit="session")
    for bad in (dict(shared_prefill=True), dict(preempt="priority")):
        with pytest.raises(ValueError):
            Simulator(sessions, Config(slots=1, kv_tokens=1e6, profile=STEP, **bad))


def test_confidence_gate_acts_only_on_confident_predictions():
    """A gate of 0 turns every tool-gap prediction down (each counted, none acted on); a gate above every stated
    sigma is the same as no gate; with spread 0 and no gate, the draws are the earlier ones (a gap_error-only run
    is unchanged)."""
    prof = Profile(decode_ms=10.0, prefill_ms=1.0, reload_ms=0.1)
    raw = [two_step(f"s{i}", 0.3 * i, gap=20.0 + 5 * i) for i in range(6)]
    sessions = build_sessions(raw, prof, unit="session")

    def go(**kw):
        cfg = Config(slots=2, kv_tokens=3000, profile=prof, policy="edf", deadline_mode="proportional", slack=3.0,
                     offload_after_s=10.0, gap_error=1.0, **kw)
        return Simulator(sessions, cfg).run()

    shut = go(gap_spread=0.5, gap_gate=0.0)
    assert shut.gated == 6 and shut.prefetches == 0
    open_ = go(gap_spread=0.5, gap_gate=1e9)
    free = go(gap_spread=0.5)
    assert open_.gated == 0 and [t.latency for t in open_.turns] == [t.latency for t in free.turns]
    assert open_.prefetches == free.prefetches > 0
    old = go()
    assert old.gated == 0 and old.prefetches > 0


def test_real_forecast_table_drives_early_give_up():
    """A table whose forecasts equal the truth gives up exactly as the oracle does; an empty table (nothing to act
    on) and a gate below every stated sigma both leave EDF unchanged."""
    prof = Profile(decode_ms=10.0, prefill_ms=1.0)
    raw = [two_step(f"s{i}", 0.2 * i, gap=2.0 + i) for i in range(8)]
    sessions = build_sessions(raw, prof, unit="session")

    def go(policy, **kw):
        cfg = Config(slots=1, kv_tokens=100000, profile=prof, policy=policy, deadline_mode="proportional", slack=1.5, **kw)
        return [t.latency for t in Simulator(sessions, cfg, Cheap(sessions, prof)).run().turns]

    exact = {(s.sid, i): (1.0, 1.0, 1.0, 1.0) for s in sessions for i in range(len(s.reqs))}
    edf, oracle = go("edf"), go("edf_giveup_oracle")
    assert oracle != edf
    assert go("edf_giveup_pred", pred_table=exact) == oracle
    assert go("edf_giveup_pred", pred_table={}) == edf
    wide = {k: (1.0, 0.1, 1.0, 10.0) for k in exact}
    assert go("edf_giveup_pred", pred_table=wide, giveup_gate=1.0) == edf


def test_time_alone_at_a_reference_batch():
    """ref_batch 1 is the empty server; ref_batch 8 adds the 7 others' share to every step: 7 x (per-request cost +
    their KV read) on each of the steps, smaller chunks, and the mixed-step prompt cost."""
    base = dict(decode_ms=0.0, prefill_ms=0.0, step_ms=10.0, step_prefill_ms=0.1, step_seq_ms=0.5, step_kv_ms=0.05,
                step_tokens=1000, step_mix=1.5)
    alone, busy = Profile(**base), Profile(**base, ref_batch=8, ref_context=2000.0)
    t1 = call_time(alone, 2000, 3000, 11)
    assert t1 == pytest.approx((2 * 10 + 0.1 * 2000 + 10 * (10 + 0.5) + 0.05 * 10 * (3000 + 5) / 1000) / 1000)
    shared = 10 + 7 * (0.5 + 0.05 * 2000 / 1000)
    t8 = call_time(busy, 2000, 3000, 11)
    assert t8 == pytest.approx((2000 / 993 * shared + 1.5 * 0.1 * 2000 + 10 * (shared + 0.5)
                                + 0.05 * 10 * (3000 + 5) / 1000) / 1000)
    assert t8 > t1


def test_forecast_quantile_table_gives_up_below_p():
    """A {probability: quantile} table read at pred_quantile: quantiles all equal to the truth give up as the oracle
    does; quantiles far below the truth (an optimistic forecast) never give up, as EDF."""
    prof = Profile(decode_ms=10.0, prefill_ms=1.0)
    raw = [two_step(f"s{i}", 0.2 * i, gap=2.0 + i) for i in range(8)]
    sessions = build_sessions(raw, prof, unit="session")

    def go(policy, **kw):
        cfg = Config(slots=1, kv_tokens=100000, profile=prof, policy=policy, deadline_mode="proportional", slack=1.5, **kw)
        return [t.latency for t in Simulator(sessions, cfg, Cheap(sessions, prof)).run().turns]

    keys = [(s.sid, i) for s in sessions for i in range(len(s.reqs))]
    exact = {k: (2.0, {0.05: 2.0, 0.5: 2.0, 0.9: 2.0}) for k in keys}
    tiny = {k: (2.0, {0.05: 1e-6, 0.5: 1e-6, 0.9: 1e-6}) for k in keys}
    assert go("edf_giveup_pred", pred_table=exact, pred_quantile=0.1) == go("edf_giveup_oracle")
    assert go("edf_giveup_pred", pred_table=tiny, pred_quantile=0.1) == go("edf")


def test_backfill_runs_a_fitting_call_while_the_first_waits_for_memory():
    """A big call holds most of the pool; a second big call (first in line by deadline) does not fit and waits. With
    backfilling, a smaller call that fits in the free memory starts meanwhile, and it finishes earlier than without;
    with room for everything, backfilling changes nothing."""
    prof = Profile(decode_ms=10.0, prefill_ms=1.0)
    raw = [raw_session("big1", 0.0, [raw_req(2500, 100, user=True, gap=None)]),
           raw_session("big2", 0.01, [raw_req(2500, 100, user=True, gap=None)]),
           raw_session("small", 0.02, [raw_req(300, 1000, user=True, gap=None)])]
    sessions = build_sessions(raw, prof, unit="session")
    cheap = Cheap(build_sessions([two_step(f"h{i}", i) for i in range(4)], prof), prof)

    def go(kv, **kw):
        cfg = Config(slots=3, kv_tokens=kv, profile=prof, policy="edf", deadline_mode="proportional", slack=4.0, **kw)
        sim = Simulator(sessions, cfg, cheap).run()
        return sim, {round(t.arrival, 3): t.latency for t in sim.turns}

    (roomy, a), (roomy_bf, b) = go(100000), go(100000, backfill=True)
    assert roomy_bf.backfills == 0 and a == b
    (tight, c), (tight_bf, d) = go(4000), go(4000, backfill=True)
    assert tight.backfills == 0 and tight_bf.backfills == 1
    assert d[0.02] < c[0.02]                     # the small call no longer waits behind the blocked one
    assert len(d) == len(c) == 3


def test_continuum_pins_on_the_step_engine_without_a_cpu_tier():
    """On the step engine (prefill_ms unused, 0) a lost cache still costs its recompute, so Continuum's TTL is positive
    for a short tool gap; before the fix the restore cost read prefill_ms and came out 0."""
    prof = Profile(decode_ms=0.0, prefill_ms=0.0, step_ms=20.0, step_prefill_ms=0.06, step_seq_ms=0.1, step_kv_ms=0.07,
                   step_tokens=2048)
    raw = [two_step(f"s{i}", 0.5 * i, gap=0.3) for i in range(20)]
    sessions = build_sessions(raw, prof, unit="session")
    cheap = Cheap(sessions, prof)
    cfg = Config(slots=2, kv_tokens=100000, profile=prof, policy="continuum", pin="ttl", deadline_mode="proportional",
                 slack=4.0, shared_prefill=False)
    sim = Simulator(sessions, cfg, cheap)
    st = sim.states[0]
    st.resident = 50000
    assert sim._ttl(st, "Read") > 0


# ---- the session oracle split into the user turn, the number of turns to come, and their sizes

def three_turns(sid="a", start=0.0):
    """User turns of 3, 1 and 2 requests."""
    return raw_session(sid, start, [
        raw_req(1000, 100, user=True, gap=1000, cat="Read"), raw_req(1000, 100, gap=1000, cat="Read"),
        raw_req(1000, 100, gap=2000, cat="Read"),
        raw_req(1000, 100, user=True, gap=3000, cat="Read"),
        raw_req(1000, 100, user=True, gap=1000, cat="Read"), raw_req(1000, 100, gap=None),
    ])


@pytest.mark.parametrize("unit", ["turn", "session"])
def test_user_turn_fields_are_the_same_whatever_the_deadline_unit(unit):
    sess = build_sessions([three_turns()], PROFILE, unit=unit)[0]
    got = [(r.uturn, r.rem_uturn, r.fut_turns, r.fut_calls) for r in sess.reqs]
    assert got == [(0, 3, 2, 3), (0, 2, 2, 3), (0, 1, 2, 3), (1, 1, 1, 2), (2, 2, 0, 0), (2, 1, 0, 0)]


def test_a_session_deadline_still_treats_the_session_as_one_turn():
    sess = build_sessions([three_turns()], PROFILE, unit="session")[0]
    assert len(sess.z) == 1 and sess.reqs[0].rem_calls == 6


def history_of_two_turn_sessions(n=25):
    raw = [raw_session(f"s{i}", i, [raw_req(1000, 100, user=True, gap=1000, cat="Read"), raw_req(1000, 100),
                                    raw_req(1000, 100, user=True, gap=None)]) for i in range(n)]
    raw = [dict(s, requests=[dict(r, gap=(1000 if j == 1 else r["gap"])) for j, r in enumerate(s["requests"])]) for s in raw]
    return Cheap(build_sessions(raw, PROFILE, unit="session"), PROFILE)


def test_history_knows_the_turn_index_and_borrows_from_earlier_turns_when_sparse():
    cheap = history_of_two_turn_sessions()
    assert cheap.future_calls(0) == pytest.approx(1.0)         # turns of 2 then 1: one request after the first turn
    assert cheap.future_calls(1) == pytest.approx(0.0)
    assert cheap.future_calls(7) == pytest.approx(0.0)         # nobody reached turn 7: the nearest earlier turn answers
    assert cheap.calls_per_uturn == pytest.approx(1.5)


def test_policies_for_the_decomposition_exist_and_pure_ones_keep_no_deadline_logic():
    for fam in ("llf", "srpt", "psrpt"):
        assert POLICIES[f"{fam}_ucur"].scope == "cur" and POLICIES[f"{fam}_ucount"].scope == "count"
    assert POLICIES["psrpt_ucur"].pure and not POLICIES["llf_ucur"].pure


def test_knowing_the_count_of_later_turns_changes_only_the_later_turns_term():
    cheap = history_of_two_turn_sessions()
    r = build_sessions([three_turns()], PROFILE, unit="session")[0].reqs[0]
    est = lambda name: estimate_remaining(r, POLICIES[name], cheap, PROFILE)
    per_call = cheap.service + cheap.gap
    # current turn true (3 calls) plus 1.0 expected later, against 2 later turns of 1.5 calls each
    assert est("llf_ucount") - est("llf_ucur") == pytest.approx((2 * 1.5 - cheap.future_calls(0)) * per_call)
    # the history estimate and the current-turn estimate differ only in their call count
    assert est("llf_ucur") - est("llf_cheap") == pytest.approx(
        ((3 + cheap.future_calls(0)) - cheap.remaining_calls(r)) * per_call)


def test_with_nothing_left_after_this_turn_the_count_variant_is_exactly_the_turn():
    cheap = history_of_two_turn_sessions()
    last = build_sessions([three_turns()], PROFILE, unit="session")[0].reqs[-2]    # first request of the final turn
    assert last.fut_turns == 0
    prefill = (PROFILE.overhead_ms + PROFILE.prefill_ms * (last.prompt - last.base)) / 1000
    expected = prefill + PROFILE.decode_ms * cheap.completion / 1000 + (last.rem_uturn - 1) * (cheap.service + cheap.gap)
    assert estimate_remaining(last, POLICIES["llf_ucount"], cheap, PROFILE) == pytest.approx(expected)


@pytest.mark.parametrize("policy", ["llf_ucur", "llf_ucount", "srpt_ucur", "psrpt_ucount"])
def test_the_decomposition_policies_run(policy):
    raw = [three_turns("a", 0), three_turns("b", 1)]
    sim = run(raw, slots=1, policy=policy, budgets=budgets_for(raw, {"a": 30.0, "b": 30.0}), cheap=cheap_for(raw))
    assert len(sim.turns) == 6
