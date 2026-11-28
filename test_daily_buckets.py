#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Witnesses for daily_buckets.py, then BREAK each guard on purpose and check that a witness turns red.

A green that cannot turn red proves nothing.

    python test_daily_buckets.py
"""
import asyncio
import contextlib
import datetime
import io
import json
import os
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import daily_buckets as db   # noqa: E402

EXAMPLE = os.path.join(HERE, "examples", "daily_buckets.example.json")


def section(title):
    print(chr(10) + "== " + title)


def witnesses(verbose=True):
    failures = []
    n = [0]

    def check(cond, name):
        n[0] += 1
        if verbose:
            print("  %-4s %2d. %s" % ("ok" if cond else "FAIL", n[0], name))
        if not cond:
            failures.append(name)

    now = db.utc_now()
    t = {"chat": {"limit": 2, "fallback": "local-small", "aliases": ["chat-free", "vision-free"]},
         "probes": {"limit": 1, "fallback": "local-small", "aliases": ["agent-free"]}}
    p = db.Buckets(t, vision=["vision-free"], local=["local-small"])
    check(p.decide("chat-free")[0] == "chat-free" and p.decide("chat-free")[0] == "chat-free",
          "under the limit: the requested alias goes through")
    check(p.decide("chat-free") == ("local-small", "chat", True), "at the limit: rewritten to the bucket's local fallback")
    check(p.decide("vision-free")[0] == "vision-free" and p.state["requests"]["vision-free"] == 1,
          "vision alias over the limit: counted, never rewritten")
    check(p.decide("chat-free", probe=True)[1] == "probes", "a probe request goes to the probes bucket")
    check(p.decide("agent-free", probe=True) == (None, "probes", True),
          "probe over the limit: no call (mock reply), never the local model")
    check(p.decide("agent-free") == ("local-small", "probes", True), "ordinary request over the limit: local fallback")
    check(p.decide("local-small") == ("local-small", None, False), "a local alias is neither capped nor rewritten")
    check(p.decide("unknown") == ("unknown", None, False) and p.state["requests"]["unknown"] == 1,
          "an alias outside the table is counted, never blocked")
    tomorrow = now + datetime.timedelta(days=1)
    check(p.decide("chat-free", now=tomorrow)[0] == "chat-free", "the next UTC day starts from zero")

    # The example config: sums, and the validator proved on planted defects.
    cfg = db.load_config(EXAMPLE)
    total = sum(b["limit"] for h in cfg["hosts"].values() for b in h.values())
    check(total < cfg["daily_quota"] and db.check_config(cfg) == [],
          "example: limits sum under the quota (margin kept), no problem found")
    bad = json.loads(json.dumps(cfg))
    bad["hosts"]["host-a"]["chat"]["aliases"] += ["local-large", "chat-paid"]
    bad["hosts"]["host-b"]["batch"]["limit"] = 900
    probs = " ".join(db.check_config(bad))
    check("local alias" in probs and "paid alias" in probs and "over the daily quota" in probs,
          "validator catches a local alias, a paid alias and a total over the quota")

    # Counters persist, and survive a re-shaped table.
    d = tempfile.mkdtemp()
    fc = os.path.join(d, "state.json")
    ta = {"a1": {"limit": 10, "fallback": "l", "aliases": ["x", "y"]}, "probes": {"limit": 5, "fallback": "l", "aliases": []}}
    pa = db.Buckets(ta, fc)
    for _ in range(3):
        pa.decide("x")
    pa.decide("y")
    pa.decide("z", probe=True)
    tb = {"b1": {"limit": 10, "fallback": "l", "aliases": ["x"]}, "b2": {"limit": 10, "fallback": "l", "aliases": ["y"]},
          "probes": {"limit": 5, "fallback": "l", "aliases": []}}
    check(db.Buckets(tb, fc).state["buckets"] == {"b1": 3, "b2": 1, "probes": 1},
          "re-shaped buckets: today's counts are KEPT (3, 1, 1)")
    check(db.Buckets(ta, fc).state["buckets"] == {"a1": 4, "probes": 1}, "counters survive a restart")
    check(not os.path.exists(fc + ".tmp") and json.load(io.open(fc, encoding="utf-8"))["limits"]["a1"] == 10,
          "state written atomically (no temp file left) with the limits")

    # The provider is the truth.
    pr = db.Buckets({"c": {"limit": 100, "fallback": "l", "aliases": ["chat-free"]},
                     "probes": {"limit": 5, "fallback": "l", "aliases": []}})
    pr.note_attempt(True)
    pr.note_attempt(True)
    pr.note_attempt(False)
    check(pr.state["free_attempts"] == 2, "every real free-tier attempt counts (retries too), a paid one does not")
    reset = int((now + datetime.timedelta(hours=3)).timestamp() * 1000)
    body = ('{"error":{"message":"Rate limit exceeded: free-models-per-day. ","code":429,"metadata":'
            '{"headers":{"X-RateLimit-Limit":"1000","X-RateLimit-Remaining":"0","X-RateLimit-Reset":"%d"}}}}' % reset)
    h429 = db.ratelimit_headers(Exception(body))
    check(h429 == {"remaining": 0, "limit": 1000, "reset_ms": reset}, "X-RateLimit headers read from a 429 body")

    class _Resp:
        _hidden_params = {"additional_headers": {"llm_provider-x-ratelimit-remaining": "412",
                                                 "llm_provider-x-ratelimit-limit": "1000"}}
    check(db.ratelimit_headers(_Resp()).get("remaining") == 412, "X-RateLimit headers read from a successful response")
    pr.note_attempt(True, h429)
    check(pr.decide("chat-free") == ("l", "c", True) and pr.decide("x", probe=True) == (None, "probes", True),
          "provider says Remaining 0: a bucket under its limit overflows anyway")
    after = datetime.datetime.fromtimestamp(reset / 1000 + 60, datetime.timezone.utc)
    check(not pr.provider_exhausted(after) and pr.decide("chat-free", now=after)[0] == "chat-free",
          "after X-RateLimit-Reset the provider is no longer exhausted")
    pp = db.Buckets({"bench": {"limit": 2, "fallback": "l", "aliases": ["bench/*"]}})
    check(pp.decide("bench/vendor/model-a:free")[1] == "bench" and pp.decide("bench/vendor/model-b:free")[0]
          == "bench/vendor/model-b:free" and pp.decide("bench/x:free") == ("l", "bench", True),
          "generic alias prefix/*: the prefix puts the call in its bucket, capped like the others")
    check(db.is_free_tier({"model": "openrouter/vendor/model:free"}) and db.is_free_tier({"model": "openrouter/openrouter/free"})
          and not db.is_free_tier({"model": "openrouter/vendor/paid-model"})
          and not db.is_free_tier({"model": "local-small", "litellm_params": {"custom_llm_provider": "openai"}}),
          "free tier recognised (:free, openrouter/free); paid and local excluded")

    # Optional paid hard stop.
    s = db.Spend({"chat-paid": "chat-free", "agent-paid": "agent-free"}, budget=10.0, margin=0.10)
    check(s.route("chat-paid") == "chat-paid", "paid: under the budget the paid alias goes through")
    s.add("chat-paid", 6.0)
    s.add("agent-paid", 3.85)
    s.add("chat-free", 5.0)
    check(s.state["usd"] == 9.85 and not s.reached(), "paid: both paid aliases add up, a free alias does not")
    s.add("agent-paid", 0.06)
    check(s.reached() and s.route("chat-paid") == "chat-free" and s.route("agent-paid") == "agent-free",
          "paid: budget - margin reached -> HARD STOP, free fallback, no error")
    check(s.route("chat-free") == "chat-free", "paid: a non-paid alias is never touched by the budget")
    check(s.route("chat-paid", now=now + datetime.timedelta(days=32)) == "chat-paid" and s.state["usd"] == 0,
          "paid: the next calendar month starts from zero")
    fs = os.path.join(d, "spend.json")
    db.Spend({"chat-paid": "chat-free"}, 10.0, path=fs).add("chat-paid", 8.5)
    check(db.Spend({"chat-paid": "chat-free"}, 10.0, path=fs).state["usd"] == 8.5, "paid: spend survives a restart")

    # The hook itself.
    hook = db.DailyBuckets(cfg=cfg, state_path=None, spend_path=None, host="host-b")
    check(set(hook.b.table) == {"batch", "chat", "probes"}, "host section chosen by name")
    check(set(db.host_table({"hosts": {"default": {"x": {}}}}, "elsewhere")) == {"x"},
          "unknown host -> the default section")
    run = lambda data: asyncio.run(hook.async_pre_call_hook(None, None, data, "completion"))
    for _ in range(30):
        run({"model": "chat-free"})
    check(run({"model": "chat-free"})["model"] == "local-small", "hook: full bucket -> data['model'] rewritten")
    for _ in range(20):
        run({"model": "batch-free", "disable_fallbacks": True})
    pd = run({"model": "batch-free", "disable_fallbacks": True})
    check(pd["model"] == "batch-free" and "probes" in pd.get("mock_response", ""),
          "hook: probe over the limit -> mock_response, model untouched")
    h2 = db.DailyBuckets(cfg=cfg, state_path=None, spend_path=None, host="host-a")
    asyncio.run(h2.async_log_failure_event({"model": "openrouter/vendor/model:free", "exception": Exception(body)},
                                           None, None, None))
    d2 = asyncio.run(h2.async_pre_call_hook(None, None, {"model": "agent-free"}, "completion"))
    check(h2.b.state["free_attempts"] == 1 and d2["model"] == "local-small",
          "hook: a failed 429 attempt is counted and its headers make every bucket overflow")
    h3 = db.DailyBuckets(cfg=cfg, state_path=None, spend_path=None, host="host-a")
    h3.spend.state["usd"] = 20.0
    d3 = asyncio.run(h3.async_pre_call_hook(None, None, {"model": "chat-paid"}, "completion"))
    check(d3["model"] == "chat-free" and h3.b.state["buckets"].get("chat") == 1,
          "hook: paid alias over budget -> free fallback, counted in its free bucket")

    def boom(*a, **k):
        raise RuntimeError("planted")
    h3.b.decide = boom
    d4 = {"model": "agent-free", "messages": []}
    check(asyncio.run(h3.async_pre_call_hook(None, None, dict(d4), "completion")) == d4,
          "hook: internal error -> request passes unchanged")

    if verbose:
        print("  %d witness(es), %d failure(s)" % (n[0], len(failures)))
    return len(failures)


def main():
    section("daily_buckets")
    with contextlib.redirect_stderr(io.StringIO()):   # the hook's own log lines
        total = witnesses()

    section("mutations: each broken guard must be caught")
    missed = 0

    def mutation(name, obj, attr, value):
        nonlocal missed
        orig = getattr(obj, attr)
        setattr(obj, attr, value)
        try:
            with contextlib.redirect_stderr(io.StringIO()):
                caught = witnesses(verbose=False) > 0
        except Exception:                 # noqa: BLE001  (a crash is a red witness too)
            caught = True
        finally:
            setattr(obj, attr, orig)
        print("  %-4s %s" % ("ok" if caught else "FAIL", name + (" -> caught" if caught else " -> NOT caught")))
        missed += 0 if caught else 1

    mutation("overflow never triggers (no rewrite)", db.Buckets, "over", lambda self, b, now=None: False)
    mutation("UTC day never resets", db, "utc_day", lambda now=None: "2000-01-01")
    mutation("provider X-RateLimit truth ignored", db.Buckets, "provider_exhausted", lambda self, now=None: False)
    mutation("provider reset time ignored", db.Buckets, "provider_exhausted",
             lambda self, now=None: self.state.get("provider_remaining") == 0)
    mutation("X-RateLimit headers never read", db, "ratelimit_headers", lambda *a: {})
    mutation("vision aliases rewritten", db.Buckets, "is_vision", lambda self, a: False)
    mutation("probes served by the local model", db.Buckets, "overflow_target",
             lambda self, b, probe: self.table[b]["fallback"])
    mutation("re-shaped table loses today's counts", db.Buckets, "recompute", lambda self: None)
    mutation("failed / free attempts not recognised", db, "is_free_tier", lambda kw: False)
    mutation("paid hard stop disabled", db.Spend, "reached", lambda self: False)
    mutation("config validator blind", db, "check_config", lambda cfg: [])

    print(chr(10) + "TOTAL: %d witness failure(s), %d mutation(s) not caught" % (total, missed))
    return 1 if (total or missed) else 0


if __name__ == "__main__":
    sys.exit(main())
