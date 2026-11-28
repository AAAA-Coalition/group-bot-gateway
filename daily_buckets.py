#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Daily request buckets on a shared free quota -- a LiteLLM proxy hook.

Why: one free quota of N requests per UTC day (OpenRouter free tier) is shared by
several bots on several hosts. When it runs out mid-morning, every bot goes mute
until midnight UTC, and nobody knows who consumed what.

Before the call (async_pre_call_hook):
  1. COUNT each request by requested alias, for the current UTC day.
  2. If the alias's bucket is over its limit, REWRITE data["model"] to the
     bucket's LOCAL fallback instead of failing. Vision aliases are counted,
     never rewritten (no local vision model assumed).
  3. A probe (disable_fallbacks=True) goes to the "probes" bucket; over the
     limit it gets an immediate mock_response, never the local model.
  4. The provider is the truth: once X-RateLimit-Remaining reached 0, every
     bucket overflows until X-RateLimit-Reset.
After the call (async_log_success_event / async_log_failure_event):
  5. Every real attempt to the free tier is counted, failed ones too (the
     provider counts them), and its X-RateLimit-* headers are recorded.
  6. Optional: a monthly USD hard stop for paid aliases (alias -> free fallback).

Counters are kept per requested alias and buckets are derived from them, so
re-shaping the table during the day keeps today's counts. On any internal
error the request goes through unchanged.

Environment:
    DAILY_BUCKETS_CONFIG   JSON table (see examples/daily_buckets.example.json)
    DAILY_BUCKETS_STATE    counters file (default <tmp>/daily-buckets/state.json)
    DAILY_BUCKETS_SPEND    paid spend file (default <tmp>/daily-buckets/spend.json)
    DAILY_BUCKETS_HOST     host section to use (default: hostname, then "default")

In the LiteLLM config:
    litellm_settings:
      callbacks: daily_buckets.proxy_handler_instance
"""
import datetime
import io
import json
import os
import re
import socket
import sys
import tempfile
import threading

try:
    from litellm.integrations.custom_logger import CustomLogger
except ImportError:                       # so that the witnesses run without LiteLLM
    class CustomLogger:                   # type: ignore[no-redef]
        pass

_DEFAULT_DIR = os.path.join(tempfile.gettempdir(), "daily-buckets")
CONFIG = os.environ.get("DAILY_BUCKETS_CONFIG", "")
STATE = os.environ.get("DAILY_BUCKETS_STATE", os.path.join(_DEFAULT_DIR, "state.json"))
SPEND = os.environ.get("DAILY_BUCKETS_SPEND", os.path.join(_DEFAULT_DIR, "spend.json"))
PROBES = "probes"
PROBE_KEY = "~probe"
PROBE_REPLY = "DAILY LIMIT: bucket %s exhausted, probe not served (no upstream call)"


def utc_now():
    return datetime.datetime.now(datetime.timezone.utc)


def utc_day(now=None):
    return (now or utc_now()).strftime("%Y-%m-%d")


def utc_month(now=None):
    return (now or utc_now()).strftime("%Y-%m")


def _write_atomic(path, obj):
    if not path:
        return
    try:
        d = os.path.dirname(path)
        if d:
            os.makedirs(d, exist_ok=True)
        tmp = path + ".tmp"
        with io.open(tmp, "w", encoding="utf-8") as f:
            f.write(json.dumps(obj, indent=1))
        os.replace(tmp, path)
    except OSError as e:
        print("daily_buckets: state not written (%s)" % e, file=sys.stderr)


def load_config(path=None):
    """The whole JSON config, or {} if there is none."""
    path = path if path is not None else CONFIG
    if not path:
        return {}
    with io.open(path, encoding="utf-8") as f:
        return json.load(f)


def host_table(cfg, host=None):
    """{bucket: {limit, fallback, aliases}} for this host, else the "default" section."""
    hosts = cfg.get("hosts") or {}
    host = host or os.environ.get("DAILY_BUCKETS_HOST") or socket.gethostname()
    return hosts.get(host) or hosts.get("default") or {}


def check_config(cfg):
    """List of problems: limits over the quota, a local or paid alias inside a free bucket, a non-local fallback."""
    problems = []
    local, paid = set(cfg.get("local") or []), set(((cfg.get("paid") or {}).get("aliases") or {}))
    quota = cfg.get("daily_quota")
    total = sum(int(b.get("limit", 0)) for t in (cfg.get("hosts") or {}).values() for b in t.values())
    if quota is not None and total > quota:
        problems.append("limits sum to %d, over the daily quota %d" % (total, quota))
    for h, t in (cfg.get("hosts") or {}).items():
        for name, b in t.items():
            for a in b.get("aliases") or []:
                if a in local:
                    problems.append("%s/%s: local alias %s in a free bucket" % (h, name, a))
                if a in paid:
                    problems.append("%s/%s: paid alias %s in a free bucket" % (h, name, a))
            if local and b.get("fallback") not in local:
                problems.append("%s/%s: fallback %s is not a local alias" % (h, name, b.get("fallback")))
    return problems


class Buckets:
    """The counting logic, without LiteLLM."""

    def __init__(self, table, path=None, vision=(), local=()):
        self.table, self.path = table, path
        self.vision, self.local = set(vision), set(local)
        self.bucket_of = {}
        for name, b in table.items():
            for a in b.get("aliases") or []:
                self.bucket_of.setdefault(a, name)
        self.lock = threading.Lock()
        self.state = self.empty()
        self.load()

    @staticmethod
    def empty(day=None):
        # forwarded: per requested alias (PROBE_KEY for probes); buckets are derived from it
        return {"day": day or utc_day(), "requests": {}, "forwarded": {}, "buckets": {}, "overflowed": {},
                "free_attempts": 0, "provider_remaining": None, "provider_limit": None,
                "provider_reset_ms": None, "provider_seen_utc": None}

    def bucket_for(self, key):
        if key == PROBE_KEY:
            return PROBES if PROBES in self.table else None
        b = self.bucket_of.get(key)
        if b is None:
            for a, name in self.bucket_of.items():   # generic "prefix/*" aliases
                if a.endswith("/*") and key.startswith(a[:-1]):
                    return name
        return b

    def recompute(self):
        """Buckets = sum of forwarded requests of their aliases, in the CURRENT table."""
        s = {}
        for key, n in (self.state.get("forwarded") or {}).items():
            b = self.bucket_for(key)
            if b:
                s[b] = s.get(b, 0) + n
        self.state["buckets"] = s

    def load(self):
        if not self.path:
            return
        try:
            with io.open(self.path, encoding="utf-8") as f:
                e = json.load(f)
            if e.get("day") == utc_day():
                for k in self.empty():
                    if k in e and k != "day":
                        self.state[k] = e[k]
                self.recompute()
        except (OSError, ValueError):
            pass

    def save(self):
        limits = {n: b.get("limit") for n, b in self.table.items()}
        _write_atomic(self.path, dict(self.state, limits=limits))

    def _roll(self, now):
        d = utc_day(now)
        if self.state["day"] != d:
            self.state = self.empty(d)

    def provider_exhausted(self, now=None):
        """The provider said Remaining <= 0, and its reset time has not passed yet."""
        r, reset = self.state.get("provider_remaining"), self.state.get("provider_reset_ms")
        if r is None or r > 0 or not reset:
            return False
        return (now or utc_now()).timestamp() * 1000 < reset

    def over(self, bucket, now=None):
        return self.state["buckets"].get(bucket, 0) >= int(self.table[bucket]["limit"]) or self.provider_exhausted(now)

    def is_vision(self, alias):
        return alias in self.vision

    def overflow_target(self, bucket, probe):
        """Probe over the limit: None (mock reply, no call). Anything else: the bucket's local fallback."""
        return None if probe else self.table[bucket]["fallback"]

    def note_attempt(self, free, headers=None, now=None):
        """One real attempt to the provider (success or failure), with its X-RateLimit headers if any."""
        with self.lock:
            self._roll(now)
            if free:
                self.state["free_attempts"] += 1
                if headers and headers.get("remaining") is not None:
                    self.state["provider_remaining"] = headers["remaining"]
                    self.state["provider_limit"] = headers.get("limit")
                    self.state["provider_reset_ms"] = headers.get("reset_ms")
                    self.state["provider_seen_utc"] = (now or utc_now()).strftime("%Y-%m-%dT%H:%M:%SZ")
            self.save()

    def decide(self, alias, probe=False, now=None):
        """(final_alias, bucket, overflowed). Counts the request."""
        with self.lock:
            self._roll(now)
            self.state["requests"][alias] = self.state["requests"].get(alias, 0) + 1
            if alias in self.local:
                self.save()
                return alias, None, False
            key = PROBE_KEY if (probe and PROBES in self.table) else alias
            bucket = self.bucket_for(key)
            if bucket is None:
                self.save()
                return alias, None, False
            if self.over(bucket, now) and (probe or not self.is_vision(alias)):
                self.state["overflowed"][bucket] = self.state["overflowed"].get(bucket, 0) + 1
                self.save()
                return self.overflow_target(bucket, probe), bucket, True
            self.state["forwarded"][key] = self.state["forwarded"].get(key, 0) + 1
            self.state["buckets"][bucket] = self.state["buckets"].get(bucket, 0) + 1
            self.save()
            return alias, bucket, False


_RX = {k: re.compile(r"x-ratelimit-%s[\"']?\s*[:=]\s*[\"']?(\d+)" % k, re.I) for k in ("remaining", "limit", "reset")}


def ratelimit_headers(*objs):
    """{remaining, limit, reset_ms} from X-RateLimit-* headers, or {}.

    They come as response headers (LiteLLM keeps them in _hidden_params
    ["additional_headers"] as "llm_provider-x-ratelimit-remaining") or, on a 429,
    inside the error body (metadata.headers). A text search covers both."""
    for o in objs:
        if o is None:
            continue
        try:
            hp = getattr(o, "_hidden_params", None)
            t = json.dumps((hp or {}).get("additional_headers") or {}) if hp else ""
        except Exception:                 # noqa: BLE001
            t = ""
        t = t + " " + str(o)
        m = _RX["remaining"].search(t)
        if m:
            out = {"remaining": int(m.group(1))}
            for k, name in (("limit", "limit"), ("reset", "reset_ms")):
                mm = _RX[k].search(t)
                out[name] = int(mm.group(1)) if mm else None
            return out
    return {}


def is_free_tier(kwargs):
    """Did the attempt target an OpenRouter free model (":free" or "openrouter/free")?"""
    lp = kwargs.get("litellm_params") or {}
    model = str(kwargs.get("model") or lp.get("model") or "")
    provider = str(lp.get("custom_llm_provider") or kwargs.get("custom_llm_provider") or "")
    if provider and provider != "openrouter" and not model.startswith("openrouter/"):
        return False
    return model.endswith(":free") or model.rstrip("/").endswith("openrouter/free")


class Spend:
    """Optional monthly USD hard stop for paid aliases: over budget - margin, alias -> its free fallback."""

    def __init__(self, aliases=None, budget=0.0, margin=0.10, path=None):
        self.aliases, self.budget, self.margin, self.path = dict(aliases or {}), float(budget), float(margin), path
        self.lock = threading.Lock()
        self.state = self.empty()
        if path:
            try:
                with io.open(path, encoding="utf-8") as f:
                    e = json.load(f)
                if e.get("month") == utc_month():
                    self.state.update({k: e[k] for k in ("usd", "calls", "by_alias", "switched") if k in e})
            except (OSError, ValueError):
                pass

    @staticmethod
    def empty(now=None):
        return {"month": utc_month(now), "usd": 0.0, "calls": 0, "by_alias": {}, "switched": 0}

    def _roll(self, now):
        if self.state["month"] != utc_month(now):
            self.state = self.empty(now)

    def reached(self):
        return bool(self.aliases) and self.state["usd"] >= self.budget - self.margin

    def route(self, alias, now=None):
        with self.lock:
            self._roll(now)
            if alias in self.aliases and self.reached():
                self.state["switched"] += 1
                self._save()
                return self.aliases[alias]
            return alias

    def add(self, alias, usd, now=None):
        if alias not in self.aliases:
            return
        with self.lock:
            self._roll(now)
            u = float(usd or 0.0)
            self.state["usd"] = round(self.state["usd"] + u, 6)
            self.state["calls"] += 1
            self.state["by_alias"][alias] = round(self.state["by_alias"].get(alias, 0.0) + u, 6)
            self._save()

    def _save(self):
        _write_atomic(self.path, dict(self.state, budget_usd=self.budget, hard_stop=self.reached()))


class DailyBuckets(CustomLogger):
    def __init__(self, cfg=None, state_path=STATE, spend_path=SPEND, host=None):
        try:
            super().__init__()
        except Exception:                 # noqa: BLE001
            pass
        if cfg is None:
            try:
                cfg = load_config()
            except (OSError, ValueError) as e:
                print("daily_buckets: config not read (%s) -- counting only" % e, file=sys.stderr)
                cfg = {}
        self.b = Buckets(host_table(cfg, host), state_path, cfg.get("vision") or (), cfg.get("local") or ())
        paid = cfg.get("paid") or {}
        self.spend = Spend(paid.get("aliases"), paid.get("budget_usd", 0.0), paid.get("margin_usd", 0.10),
                           spend_path if paid.get("aliases") else None)

    async def async_pre_call_hook(self, user_api_key_dict, cache, data, call_type):
        try:
            if not isinstance(data, dict) or not data.get("model"):
                return data
            alias = self.spend.route(data["model"])
            if alias != data["model"]:
                print("daily_buckets: paid budget reached -> %s served by %s" % (data["model"], alias), file=sys.stderr)
                data["model"] = alias
            final, bucket, overflowed = self.b.decide(alias, probe=bool(data.get("disable_fallbacks")))
            if overflowed and final is None:
                data["mock_response"] = PROBE_REPLY % bucket
            elif overflowed:
                data["model"] = final
                print("daily_buckets: bucket %s full -> %s served by %s" % (bucket, alias, final), file=sys.stderr)
        except Exception as e:            # noqa: BLE001
            print("daily_buckets: error ignored (%s)" % e, file=sys.stderr)
        return data

    async def async_log_success_event(self, kwargs, response_obj, start_time, end_time):
        try:
            if is_free_tier(kwargs):
                self.b.note_attempt(True, ratelimit_headers(response_obj))
            slo = kwargs.get("standard_logging_object") or {}
            group = slo.get("model_group") or ((kwargs.get("litellm_params") or {}).get("metadata") or {}).get(
                "model_group")
            cost = kwargs.get("response_cost")
            self.spend.add(group, cost if cost is not None else slo.get("response_cost"))
        except Exception as e:            # noqa: BLE001
            print("daily_buckets: success not counted (%s)" % e, file=sys.stderr)

    async def async_log_failure_event(self, kwargs, response_obj, start_time, end_time):
        # a failed attempt counts too; a 429 carries X-RateLimit-Remaining in its body
        try:
            if is_free_tier(kwargs):
                self.b.note_attempt(True, ratelimit_headers(kwargs.get("exception"), response_obj,
                                                            kwargs.get("traceback_exception")))
        except Exception as e:            # noqa: BLE001
            print("daily_buckets: failure not counted (%s)" % e, file=sys.stderr)


proxy_handler_instance = DailyBuckets()
