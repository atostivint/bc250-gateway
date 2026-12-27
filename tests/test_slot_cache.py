"""Unit and integration tests for the auto slot-cache manager (ticket #358).

The manager is exercised against a fake HTTP backend (no network, no GPU): the
slot endpoints are `GET/POST {backend}/upstream/<model>/slots/<slot>` with
`?action=save|restore`, exactly the llama-swap v273 upstream route.
"""
from __future__ import annotations

import asyncio
import json
import re
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import httpx

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import gateway
import proxy
import slot_cache
from slot_cache import (
    SlotCacheManager,
    StreamUsageTap,
    _valid_cache_filename,
    estimate_prompt_tokens,
    extract_prefix,
    parse_prompt_tokens,
    prefix_fingerprint,
    sanitize_model_name,
)

MODEL_A = "Muse-Glimmer-1.5-30B-12.4G-DMix-IQ3_M"
MODEL_B = "Qwen3.6-35B-A3B-UD-IQ2_XXS"
MODEL_C = "NVIDIA-Nemotron-3.5-Bolt-E4B-UD-Q4_K_XL"

TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "read_file",
            "description": "Read a file from disk",
            "parameters": {
                "type": "object",
                "properties": {"path": {"type": "string"}},
                "required": ["path"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "terminal",
            "description": "Run a shell command",
            "parameters": {
                "type": "object",
                "properties": {"command": {"type": "string"}},
            },
        },
    },
]


def _sse(obj: Any) -> bytes:
    """One SSE data line carrying a JSON object, exactly as llama-server sends it."""
    return ("data: " + json.dumps(obj) + "\n\n").encode("utf-8")


def make_payload(system: str | None = "You are Hermes, a helpful agent.\n" + "x" * 9000,
                 tools: Any = TOOLS, user: str = "hello",
                 model: str = MODEL_A, stream: bool = False) -> dict[str, Any]:
    messages: list[dict[str, Any]] = []
    if system is not None:
        messages.append({"role": "system", "content": system})
    messages.append({"role": "user", "content": user})
    payload: dict[str, Any] = {"model": model, "messages": messages}
    if tools is not None:
        payload["tools"] = tools
    if stream:
        payload["stream"] = True
    return payload


class Clock:
    def __init__(self, start: float = 1000.0) -> None:
        self.t = start

    def now(self) -> float:
        return self.t

    def mono(self) -> float:
        return self.t

    def advance(self, dt: float) -> None:
        self.t += dt


@dataclass
class SlotCall:
    method: str
    url: str
    params: dict[str, Any] | None
    json: dict[str, Any] | None


class FakeSlotHTTP:
    """Fake backend for the slot endpoints; records every call in order."""

    def __init__(self, events: list[Any] | None = None) -> None:
        self.calls: list[SlotCall] = []
        self.get_calls: list[SlotCall] = []
        self.post_calls: list[SlotCall] = []
        self.events = events if events is not None else []
        self.get_handler: Any = None
        self.post_handler: Any = None
        self.closed = False
        self.default_tokens = 2500
        self.default_bytes = 4096

    async def get(self, url: str, **kwargs: Any) -> httpx.Response:
        call = SlotCall("GET", url, None, None)
        self.calls.append(call)
        self.get_calls.append(call)
        self.events.append(("slot_get", url))
        if self.get_handler is not None:
            return await self.get_handler(url, kwargs)
        return httpx.Response(200, json=[{"id": 0, "is_processing": False}])

    async def post(self, url: str, **kwargs: Any) -> httpx.Response:
        params = dict(kwargs.get("params") or {})
        payload = kwargs.get("json")
        call = SlotCall("POST", url, params, payload)
        self.calls.append(call)
        self.post_calls.append(call)
        self.events.append(("slot_" + str(params.get("action")), url,
                            (payload or {}).get("filename")))
        if self.post_handler is not None:
            return await self.post_handler(url, params, payload)
        action = params.get("action")
        filename = (payload or {}).get("filename", "")
        if action == "save":
            return httpx.Response(200, json={
                "id_slot": 0, "filename": filename, "n_saved": self.default_tokens,
                "n_written": self.default_bytes, "timings": {"save_ms": 1.0}})
        if action == "restore":
            return httpx.Response(200, json={
                "id_slot": 0, "filename": filename, "n_restored": self.default_tokens,
                "n_read": self.default_bytes, "timings": {"restore_ms": 1.0}})
        return httpx.Response(400, json={"error": "unknown action"})

    async def aclose(self) -> None:
        self.closed = True


def remote_cfg(tmp_path: Path, **overrides: Any) -> gateway.Config:
    """Remote mode: slot_save_path is not a local directory (pod in k3s)."""
    values: dict[str, Any] = {
        "backend_url": "http://backend:8080",
        "models_cache": str(tmp_path / "models.json"),
        "keepawake_file": str(tmp_path / "keep-awake"),
        "slot_cache_enabled": True,
        "slot_cache_path": str(tmp_path / "card-nvme" / "slot-cache"),
        "slot_cache_state_file": str(tmp_path / "slot-cache-index.json"),
        "slot_cache_idle_delay_s": 0.01,
        "slot_cache_flush_timeout_s": 0.5,
        "slot_cache_restore_timeout_s": 0.2,
        "slot_cache_save_timeout_s": 0.5,
        "slot_cache_load_timeout_s": 0.2,
        "slot_cache_min_prompt_tokens": 2000,
        "slot_cache_max_files": 4,
        "slot_cache_max_bytes": 1_500_000_000,
        "slot_cache_cold_after_idle_s": 55.0,
    }
    values.update(overrides)
    return gateway.Config(**values)


def make_mgr(cfg: gateway.Config, http: FakeSlotHTTP | None = None,
             clock: Clock | None = None) -> tuple[SlotCacheManager, FakeSlotHTTP, Clock]:
    http = http or FakeSlotHTTP()
    clock = clock or Clock()
    mgr = SlotCacheManager(cfg, http=http, now=clock.now, mono=clock.mono)
    return mgr, http, clock


def make_local(cfg: gateway.Config, tmp_path: Path, size: int = 4096) -> tuple[FakeSlotHTTP, Path]:
    """Local mode: slot_save_path exists and the fake backend writes real files."""
    cache_dir = tmp_path / "card-nvme" / "slot-cache"
    cache_dir.mkdir(parents=True, exist_ok=True)
    http = FakeSlotHTTP()

    async def post_handler(url: str, params: dict[str, Any], payload: dict[str, Any]) -> httpx.Response:
        action = params.get("action")
        filename = (payload or {}).get("filename", "")
        if action == "save":
            (cache_dir / filename).write_bytes(b"K" * size)
            return httpx.Response(200, json={
                "id_slot": 0, "filename": filename, "n_saved": 3000,
                "n_written": size, "timings": {"save_ms": 1.0}})
        if action == "restore":
            if not (cache_dir / filename).is_file():
                return httpx.Response(404, json={"error": {"message": "File Not Found"}})
            return httpx.Response(200, json={
                "id_slot": 0, "filename": filename, "n_restored": 3000,
                "n_read": size, "timings": {"restore_ms": 1.0}})
        return httpx.Response(400, json={"error": "unknown action"})

    http.post_handler = post_handler
    return http, cache_dir


async def complete_turn(mgr: SlotCacheManager, model: str, *, system: str | None = None,
                        tools: Any = TOOLS, user: str = "u", prompt_tokens: int = 3000,
                        epoch: Any = None) -> slot_cache.SlotContext:
    extra: dict[str, Any] = {}
    if system is not None:
        extra["system"] = system
    payload = make_payload(model=model, user=user, tools=tools, **extra)
    ctx = mgr.prepare(model, "v1/chat/completions", payload)
    assert ctx is not None
    await mgr.ensure_ready(model, ctx, epoch=epoch)
    mgr.after_response(model, ctx, prompt_tokens=prompt_tokens, ok=True)
    return ctx


# --------------------------------------------------------------------------- #
# 1. prefix fingerprint & filename
# --------------------------------------------------------------------------- #
def test_prefix_fingerprint_stable_ignores_user_and_later_messages() -> None:
    p1 = make_payload(user="bonjour")
    p2 = make_payload(user="a completely different, much longer user question " * 20)
    h1 = prefix_fingerprint(MODEL_A, p1)
    h2 = prefix_fingerprint(MODEL_A, p2)
    assert h1 is not None and len(h1) == 12
    assert re.fullmatch(r"[0-9a-f]{12}", h1)
    assert h1 == h2
    # Assistant / tool result / later user turns are not part of the prefix.
    p3 = json.loads(json.dumps(p1))
    p3["messages"] += [
        {"role": "assistant", "content": "calling a tool"},
        {"role": "tool", "tool_call_id": "1", "content": "tool output"},
        {"role": "user", "content": "follow-up"},
    ]
    assert prefix_fingerprint(MODEL_A, p3) == h1


def test_prefix_fingerprint_changes_with_system_tools_and_model() -> None:
    base = make_payload()
    h = prefix_fingerprint(MODEL_A, base)
    assert prefix_fingerprint(MODEL_A, make_payload(system="another system prompt")) != h
    other_tools = [dict(TOOLS[0], function=dict(TOOLS[0]["function"], description="changed"))]
    assert prefix_fingerprint(MODEL_A, make_payload(tools=other_tools)) != h
    assert prefix_fingerprint(MODEL_A, make_payload(tools=None)) != h
    assert prefix_fingerprint(MODEL_B, base) != h
    assert prefix_fingerprint(MODEL_A, make_payload(tools=TOOLS[1:])) != h


def test_prefix_fingerprint_canonicalises_key_order() -> None:
    t1 = [{"type": "function", "function": {"name": "f", "description": "d"}}]
    t2 = [{"function": {"description": "d", "name": "f"}, "type": "function"}]
    assert prefix_fingerprint(MODEL_A, make_payload(tools=t1)) == \
        prefix_fingerprint(MODEL_A, make_payload(tools=t2))


def test_extract_prefix_excludes_user_content_and_requires_a_prefix() -> None:
    secret = "USER-SECRET-CONTENT-XYZ-123"
    p1 = make_payload(user=secret, system="sys", tools=None)
    p2 = make_payload(user="other", system="sys", tools=None)
    pref1 = extract_prefix(MODEL_A, p1)
    pref2 = extract_prefix(MODEL_A, p2)
    assert pref1 is not None and pref2 is not None
    assert pref1.prefix_hash == pref2.prefix_hash
    assert secret not in pref1.filename
    # No system message and no tools: not a stable prefix, nothing to cache.
    assert extract_prefix(MODEL_A, {"model": MODEL_A, "messages": [{"role": "user", "content": "hi"}]}) is None
    assert extract_prefix(MODEL_A, {"model": MODEL_A, "messages": []}) is None
    assert extract_prefix("", make_payload()) is None
    assert extract_prefix(MODEL_A, "not a dict") is None
    # Tools alone are a valid prefix (system absent).
    only_tools = {"model": MODEL_A, "messages": [{"role": "user", "content": "hi"}], "tools": TOOLS}
    assert extract_prefix(MODEL_A, only_tools) is not None
    # developer role counts as system.
    dev = {"model": MODEL_A, "messages": [{"role": "developer", "content": "sys"}]}
    assert extract_prefix(MODEL_A, dev) is not None


def test_filename_is_sanitised_and_validated() -> None:
    pref = extract_prefix("org/Model:7B (q4)..weird", make_payload(model="org/Model:7B (q4)..weird", tools=None))
    assert pref is not None
    assert re.fullmatch(r"gw-[A-Za-z0-9._-]+-[0-9a-f]{12}\.bin", pref.filename)
    assert "/" not in pref.filename and "\\" not in pref.filename and " " not in pref.filename
    assert pref.filename.startswith("gw-org_Model_7B_q4_")
    assert _valid_cache_filename(pref.filename)
    assert sanitize_model_name("...") == "model"
    assert sanitize_model_name("A" * 200) == "A" * 64
    for bad in ["../gw-a.bin", "gw-a/b.bin", "gw-a\\b.bin", "other.bin", "gw-..-abc.bin", "gw-a.bin/", ""]:
        assert not _valid_cache_filename(bad), bad


# --------------------------------------------------------------------------- #
# 2. prompt token reading / estimation
# --------------------------------------------------------------------------- #
def test_parse_prompt_tokens_from_usage_or_timings() -> None:
    assert parse_prompt_tokens(b'{"usage":{"prompt_tokens":2345,"completion_tokens":10}}') == 2345
    assert parse_prompt_tokens(b'{"timings":{"prompt_n":777}}') == 777
    assert parse_prompt_tokens(b'{"usage":{"prompt_tokens":0},"timings":{"prompt_n":321}}') == 321
    assert parse_prompt_tokens(b'{"usage":{"completion_tokens":5}}') is None
    assert parse_prompt_tokens(b"not json") is None
    assert parse_prompt_tokens(b"") is None
    assert parse_prompt_tokens(None) is None


def test_estimate_prompt_tokens_counts_messages_and_tools() -> None:
    small = estimate_prompt_tokens(make_payload(system="a" * 40, tools=None, user="b" * 40))
    large = estimate_prompt_tokens(make_payload(system="a" * 4000, tools=TOOLS, user="c" * 4000))
    assert small == 20
    assert large > 2000
    assert estimate_prompt_tokens({}) == 0
    assert estimate_prompt_tokens({"messages": [{"role": "user", "content": [{"type": "text", "text": "x" * 40}]}]}) == 10


def test_stream_usage_tap_scans_split_sse_chunks() -> None:
    tap = StreamUsageTap()
    chunks = [
        b'data: {"choices":[{"delta":{"content":"hi"}}]}\n\n',
        b'data: {"choices":[],"usage":{"prompt_',
        b'tokens": 4321, "completion_tokens": 7}}\n\n',
        b"data: [DONE]\n\n",
    ]
    for chunk in chunks:
        tap.feed(chunk)
    assert tap.tokens() == 4321
    tap2 = StreamUsageTap()
    tap2.feed(b'data: {"usage":{"prompt_tokens":100}}\n\ndata: {"usage":{"prompt_tokens":200}}\n\n')
    assert tap2.tokens() == 200


def test_stream_usage_tap_ignores_generated_content_and_non_usage_json() -> None:
    tap = StreamUsageTap()
    # Generated text / tool arguments that merely spell the field are ignored.
    tap.feed(_sse({"choices": [{"delta": {"content": 'if n: print("prompt_tokens": 99999)'}}]}))
    tap.feed(_sse({"choices": [{"delta": {"tool_calls": [
        {"function": {"arguments": '{"prompt_tokens": 77777}'}}]}}]}))
    tap.feed(_sse({"choices": [{"delta": {"content": '{"usage":{"prompt_tokens": 123}}'}}]}))
    tap.feed(_sse({"choices": [], "extra": {"prompt_tokens": 55555}}))
    tap.feed(b"raw prompt_tokens: 44444 without data prefix\n\n")
    tap.feed(_sse({"prompt_tokens": 33333}))            # not under usage/timings
    tap.feed(_sse({"usage": "prompt_tokens 22222"}))    # usage is not an object
    assert tap.tokens() is None
    # A real usage object is taken, even alongside choices.
    tap.feed(_sse({"choices": [{"delta": {"content": ""}}],
                   "usage": {"prompt_tokens": 4321, "completion_tokens": 1}}))
    assert tap.tokens() == 4321
    # Later generated content cannot overwrite it.
    tap.feed(_sse({"choices": [{"delta": {"content": '"prompt_tokens": 88888'}}]}))
    assert tap.tokens() == 4321
    # timings.prompt_n is accepted when usage is absent; usage wins otherwise.
    tap3 = StreamUsageTap()
    assert tap3.tokens() is None
    tap3.feed(_sse({"timings": {"prompt_n": 777}}))
    assert tap3.tokens() == 777
    tap3.feed(_sse({"usage": {"prompt_tokens": 900}, "timings": {"prompt_n": 777}}))
    assert tap3.tokens() == 900
    # A single oversized line cannot grow the carry buffer without bound.
    tap4 = StreamUsageTap()
    tap4.feed(b"data: " + b"x" * (StreamUsageTap._MAX_CARRY * 2))
    assert len(tap4._carry) <= StreamUsageTap._MAX_CARRY
    assert tap4.tokens() is None


# --------------------------------------------------------------------------- #
# 3. threshold, auto-save, filename, non-blocking
# --------------------------------------------------------------------------- #
def test_threshold_2000_skips_small_and_saves_at_threshold(tmp_path: Path) -> None:
    async def scenario() -> None:
        cfg = remote_cfg(tmp_path)
        mgr, http, _ = make_mgr(cfg)
        payload = make_payload()
        ctx1 = mgr.prepare(MODEL_A, "v1/chat/completions", payload)
        await mgr.ensure_ready(MODEL_A, ctx1)
        mgr.after_response(MODEL_A, ctx1, prompt_tokens=1999, ok=True)
        assert mgr.stats["skipped_small"] == 1
        assert not mgr._pending
        await mgr.flush_pending()
        assert not [c for c in http.post_calls if c.params.get("action") == "save"]

        ctx2 = mgr.prepare(MODEL_A, "v1/chat/completions", payload)
        await mgr.ensure_ready(MODEL_A, ctx2)
        mgr.after_response(MODEL_A, ctx2, prompt_tokens=2000, ok=True)
        assert mgr.stats["candidates"] == 1
        assert MODEL_A in mgr._pending
        await mgr.flush_pending()
        saves = [c for c in http.post_calls if c.params.get("action") == "save"]
        assert len(saves) == 1
        assert saves[0].json == {"filename": ctx2.prefix.filename}
    asyncio.run(scenario())


def test_save_posts_expected_url_params_filename_and_indexes_entry(tmp_path: Path) -> None:
    async def scenario() -> None:
        cfg = remote_cfg(tmp_path)
        mgr, http, clock = make_mgr(cfg)
        ctx = await complete_turn(mgr, MODEL_A, prompt_tokens=3456)
        await mgr.flush_pending()
        assert len(http.post_calls) == 1
        call = http.post_calls[0]
        assert call.method == "POST"
        assert call.url == f"http://backend:8080/upstream/{MODEL_A}/slots/0"
        assert call.params == {"action": "save"}
        expected = f"gw-{MODEL_A}-{ctx.prefix.prefix_hash}.bin"
        assert ctx.prefix.filename == expected
        assert call.json == {"filename": expected}
        assert http.get_calls == []          # warm/cold cache miss never probes
        assert mgr.stats["saves"] == 1
        snap = mgr.snapshot()
        assert snap["enabled"] is True and snap["mode"] == "remote"
        assert [e["filename"] for e in snap["entries"]] == [expected]
        assert snap["entries"][0]["size_bytes"] == 4096
        assert snap["last_save"]["model"] == MODEL_A
        assert snap["last_save"]["prompt_tokens"] == 3456
        # The persistent index survives a restart (remote bookkeeping).
        mgr2, _http2, _ = make_mgr(cfg)
        assert expected in mgr2._entries
        # A later successful turn with the same prefix does not re-save.
        ctx2 = mgr.prepare(MODEL_A, "v1/chat/completions", make_payload())
        mgr.after_response(MODEL_A, ctx2, prompt_tokens=3456, ok=True)
        await mgr.flush_pending()
        assert mgr.stats["saves"] == 1
        assert mgr.stats["skipped_cached"] == 1
        assert len(http.post_calls) == 1
        _ = clock
    asyncio.run(scenario())


def test_usage_or_estimated_tokens_trigger_save(tmp_path: Path) -> None:
    async def scenario() -> None:
        cfg = remote_cfg(tmp_path)
        mgr, http, _ = make_mgr(cfg)
        # No prompt_tokens given (streaming without usage): falls back to estimate.
        payload = make_payload(system="s" * 9000, tools=TOOLS, user="u")
        assert estimate_prompt_tokens(payload) >= 2000
        ctx = mgr.prepare(MODEL_A, "v1/chat/completions", payload)
        await mgr.ensure_ready(MODEL_A, ctx)
        mgr.after_response(MODEL_A, ctx, prompt_tokens=None, ok=True)
        assert mgr._pending[MODEL_A].prompt_tokens == estimate_prompt_tokens(payload)
        await mgr.flush_pending()
        assert mgr.stats["saves"] == 1
        assert len(http.post_calls) == 1
    asyncio.run(scenario())


def test_after_response_is_non_blocking_and_debounce_timer_saves(tmp_path: Path) -> None:
    async def scenario() -> None:
        cfg = remote_cfg(tmp_path, slot_cache_idle_delay_s=0.02)
        http = FakeSlotHTTP()

        async def slow_save(url: str, params: dict[str, Any], payload: dict[str, Any]) -> httpx.Response:
            await asyncio.sleep(0.2)
            return httpx.Response(200, json={"id_slot": 0, "filename": payload["filename"],
                                              "n_saved": 3000, "n_written": 4096})

        http.post_handler = slow_save
        mgr, _, _ = make_mgr(cfg, http=http)
        ctx = mgr.prepare(MODEL_A, "v1/chat/completions", make_payload())
        await mgr.ensure_ready(MODEL_A, ctx)
        t0 = time.monotonic()
        mgr.after_response(MODEL_A, ctx, prompt_tokens=3000, ok=True)
        assert time.monotonic() - t0 < 0.05      # scheduling never waits for the save
        assert mgr.stats["saves"] == 0
        for _ in range(50):
            if mgr.stats["saves"] == 1:
                break
            await asyncio.sleep(0.02)
        assert mgr.stats["saves"] == 1
        assert len(http.post_calls) == 1
        await mgr.close()
        assert http.closed is True
    asyncio.run(scenario())


def test_aborted_or_failed_warm_turn_reschedules_pending_save_debounce(tmp_path: Path) -> None:
    async def scenario() -> None:
        for finish in ("abort", "failed_response"):
            cfg = remote_cfg(tmp_path / finish, slot_cache_idle_delay_s=0.05)
            mgr, http, _ = make_mgr(cfg)
            ctx_ok = await complete_turn(mgr, MODEL_A, prompt_tokens=3000, epoch=("w1", 1.0))
            assert MODEL_A in mgr._pending
            # Next warm request arrives before the debounce fires: ensure_ready
            # cancels the pending timer while the turn is in flight.
            ctx_next = mgr.prepare(MODEL_A, "v1/chat/completions", make_payload())
            await mgr.ensure_ready(MODEL_A, ctx_next, epoch=("w1", 1.0))
            assert MODEL_A not in mgr._timers
            # That turn ends without a successful response.
            if finish == "abort":
                mgr.abort(MODEL_A, ctx_next)
            else:
                mgr.after_response(MODEL_A, ctx_next, prompt_tokens=None, ok=False)
            assert MODEL_A in mgr._pending
            assert MODEL_A in mgr._timers and not mgr._timers[MODEL_A].done()
            for _ in range(100):
                if mgr.stats["saves"] == 1:
                    break
                await asyncio.sleep(0.02)
            assert mgr.stats["saves"] == 1, finish
            assert mgr.stats["save_failures"] == 0
            assert MODEL_A not in mgr._pending
            saves = [c for c in http.post_calls if c.params.get("action") == "save"]
            assert len(saves) == 1
            assert saves[0].json == {"filename": ctx_ok.prefix.filename}
            await mgr.close()
    asyncio.run(scenario())


def test_debounce_skipped_while_in_flight_resumes_after_abort(tmp_path: Path) -> None:
    async def scenario() -> None:
        cfg = remote_cfg(tmp_path, slot_cache_idle_delay_s=0.03)
        mgr, http, _ = make_mgr(cfg)
        ctx_ok = await complete_turn(mgr, MODEL_A, prompt_tokens=3000, epoch=("w1", 1.0))
        mgr._cancel_timer(MODEL_A)                 # control the timer by hand
        # Simulate a timer firing while a turn is still in flight: it must not
        # save, and must leave the pending candidate for abort() to resume.
        ghost = slot_cache.SlotContext(id=9999, prefix=ctx_ok.prefix)
        mgr._inflight.setdefault(MODEL_A, set()).add(ghost.id)
        mgr._schedule_timer(MODEL_A)
        await asyncio.sleep(0.08)
        assert mgr.stats["saves"] == 0
        assert MODEL_A in mgr._pending
        assert MODEL_A not in mgr._timers
        mgr.abort(MODEL_A, ghost)
        for _ in range(100):
            if mgr.stats["saves"] == 1:
                break
            await asyncio.sleep(0.02)
        assert mgr.stats["saves"] == 1
        assert len([c for c in http.post_calls if c.params.get("action") == "save"]) == 1
        await mgr.close()
    asyncio.run(scenario())


def test_no_save_on_failed_response_or_abort(tmp_path: Path) -> None:
    async def scenario() -> None:
        cfg = remote_cfg(tmp_path)
        mgr, http, _ = make_mgr(cfg)
        ctx = mgr.prepare(MODEL_A, "v1/chat/completions", make_payload())
        await mgr.ensure_ready(MODEL_A, ctx)
        mgr.after_response(MODEL_A, ctx, prompt_tokens=5000, ok=False)
        await mgr.flush_pending()
        assert mgr.stats["candidates"] == 0
        assert mgr.stats["saves"] == 0
        assert http.post_calls == []
        ctx2 = mgr.prepare(MODEL_A, "v1/chat/completions", make_payload())
        await mgr.ensure_ready(MODEL_A, ctx2)
        mgr.abort(MODEL_A, ctx2)
        await mgr.flush_pending()
        assert mgr.stats["saves"] == 0
        assert http.post_calls == []
    asyncio.run(scenario())


# --------------------------------------------------------------------------- #
# 4. restore after model switch / backend epoch, not when warm
# --------------------------------------------------------------------------- #
def test_restore_before_request_after_model_switch_and_epoch(tmp_path: Path) -> None:
    async def scenario() -> None:
        cfg = remote_cfg(tmp_path)
        mgr, http, clock = make_mgr(cfg)
        # A served, saved.
        await complete_turn(mgr, MODEL_A, prompt_tokens=3000, epoch=("w1", 1.0))
        await mgr.flush_pending()
        # B is cold: A's file is not B's, so no restore call for B.
        await complete_turn(mgr, MODEL_B, prompt_tokens=3000, epoch=("w1", 1.0))
        await mgr.flush_pending()
        # While B is still warm, a new B request is NOT cold: no probe, no restore.
        calls_before = len(http.calls)
        ctx_warm = mgr.prepare(MODEL_B, "v1/chat/completions", make_payload(model=MODEL_B))
        await mgr.ensure_ready(MODEL_B, ctx_warm, epoch=("w1", 1.0))
        mgr.after_response(MODEL_B, ctx_warm, prompt_tokens=3000, ok=True)
        assert len(http.calls) == calls_before
        assert ctx_warm.restored is False
        await mgr.flush_pending()

        # Back to A: model change -> warmup GET then restore POST, in that order.
        calls_before = len(http.calls)
        epoch = ("w1", 1.0)
        ctx_restore = mgr.prepare(MODEL_A, "v1/chat/completions", make_payload())
        await mgr.ensure_ready(MODEL_A, ctx_restore, epoch=epoch)
        new_calls = http.calls[calls_before:]
        assert [c.method for c in new_calls] == ["GET", "POST"]
        assert new_calls[0].url == f"http://backend:8080/upstream/{MODEL_A}/slots/0"
        assert new_calls[1].params == {"action": "restore"}
        assert new_calls[1].json == {"filename": ctx_restore.prefix.filename}
        assert ctx_restore.restored is True
        assert mgr.stats["restores"] == 1
        assert mgr.snapshot()["last_restore"]["model"] == MODEL_A
        assert mgr._entries[ctx_restore.prefix.filename].last_used_at == clock.now()

        # A is now warm: a following A request does not restore again.
        calls_before = len(http.calls)
        ctx_warm_a = mgr.prepare(MODEL_A, "v1/chat/completions", make_payload())
        await mgr.ensure_ready(MODEL_A, ctx_warm_a, epoch=epoch)
        mgr.after_response(MODEL_A, ctx_warm_a, prompt_tokens=3000, ok=True)
        assert len(http.calls) == calls_before
        assert ctx_warm_a.restored is False
        await mgr.flush_pending()

        # Same model, new backend epoch (wake / restart): cold again -> restore.
        clock.advance(1)
        calls_before = len(http.calls)
        ctx_epoch = mgr.prepare(MODEL_A, "v1/chat/completions", make_payload())
        await mgr.ensure_ready(MODEL_A, ctx_epoch, epoch=("w2", 2.0))
        new_calls = http.calls[calls_before:]
        assert [c.method for c in new_calls] == ["GET", "POST"]
        assert new_calls[1].params == {"action": "restore"}
        assert ctx_epoch.restored is True
        assert mgr.stats["restores"] == 2
    asyncio.run(scenario())


def test_restore_is_skipped_on_cache_miss(tmp_path: Path) -> None:
    async def scenario() -> None:
        cfg = remote_cfg(tmp_path)
        mgr, http, _ = make_mgr(cfg)
        ctx = mgr.prepare(MODEL_A, "v1/chat/completions", make_payload())
        await mgr.ensure_ready(MODEL_A, ctx, epoch=("w1", 1.0))
        assert http.calls == []                  # cache miss: normal request path
        assert ctx.restored is False
        assert mgr.stats["restore_misses"] == 1
        # The request is still tracked; its successful completion schedules a save.
        mgr.after_response(MODEL_A, ctx, prompt_tokens=3000, ok=True)
        assert MODEL_A in mgr._pending
    asyncio.run(scenario())


def test_idle_unload_marks_same_model_cold(tmp_path: Path) -> None:
    async def scenario() -> None:
        cfg = remote_cfg(tmp_path, slot_cache_cold_after_idle_s=55.0)
        mgr, http, clock = make_mgr(cfg)
        await complete_turn(mgr, MODEL_A, prompt_tokens=3000)
        await mgr.flush_pending()
        clock.advance(10)
        calls_before = len(http.calls)
        ctx1 = mgr.prepare(MODEL_A, "v1/chat/completions", make_payload())
        await mgr.ensure_ready(MODEL_A, ctx1)
        assert len(http.calls) == calls_before   # still warm after 10 s
        mgr.after_response(MODEL_A, ctx1, prompt_tokens=3000, ok=True)
        clock.advance(60)                        # > 55 s idle: llama-swap unloaded it
        ctx2 = mgr.prepare(MODEL_A, "v1/chat/completions", make_payload())
        await mgr.ensure_ready(MODEL_A, ctx2)
        new_calls = http.calls[calls_before:]
        assert [c.method for c in new_calls] == ["GET", "POST"]
        assert new_calls[1].params == {"action": "restore"}
        assert ctx2.restored is True
    asyncio.run(scenario())


def test_idle_unload_ignored_while_same_model_stream_in_flight(tmp_path: Path) -> None:
    async def scenario() -> None:
        cfg = remote_cfg(tmp_path, slot_cache_cold_after_idle_s=55.0)
        mgr, http, clock = make_mgr(cfg)
        await complete_turn(mgr, MODEL_A, prompt_tokens=3000, epoch=("w1", 1.0))
        await mgr.flush_pending()
        assert len(mgr._entries) == 1
        # A long stream starts on the warm model and stays in flight.
        ctx_long = mgr.prepare(MODEL_A, "v1/chat/completions", make_payload())
        await mgr.ensure_ready(MODEL_A, ctx_long, epoch=("w1", 1.0))
        assert mgr.in_flight(MODEL_A) == 1
        calls_before = len(http.calls)
        clock.advance(120)                       # far beyond cold_after_idle_s
        # Concurrent request for the SAME model: must be treated as warm.
        ctx_concurrent = mgr.prepare(MODEL_A, "v1/chat/completions", make_payload())
        await mgr.ensure_ready(MODEL_A, ctx_concurrent, epoch=("w1", 1.0))
        assert http.calls[calls_before:] == []   # no warmup GET, no restore POST
        assert ctx_concurrent.restored is False
        assert mgr.stats["restores"] == 0
        assert mgr._warm_at == clock.now()       # warm activity refreshed the clock
        mgr.abort(MODEL_A, ctx_concurrent)
        mgr.after_response(MODEL_A, ctx_long, prompt_tokens=3000, ok=True)
        mgr.abort(MODEL_A, ctx_long)
        # Once nothing is in flight, the idle heuristic applies again.
        clock.advance(120)
        ctx_after = mgr.prepare(MODEL_A, "v1/chat/completions", make_payload())
        await mgr.ensure_ready(MODEL_A, ctx_after, epoch=("w1", 1.0))
        new_calls = http.calls[calls_before:]
        assert [c.method for c in new_calls] == ["GET", "POST"]
        assert new_calls[1].params == {"action": "restore"}
        assert ctx_after.restored is True
    asyncio.run(scenario())


# --------------------------------------------------------------------------- #
# 5. quotas & LRU eviction (local and remote)
# --------------------------------------------------------------------------- #
def test_quota_max_files_evicts_lru_file_locally(tmp_path: Path) -> None:
    async def scenario() -> None:
        cfg = remote_cfg(tmp_path, slot_cache_max_files=2)
        http, cache_dir = make_local(cfg, tmp_path)
        mgr, _, clock = make_mgr(cfg, http=http)
        assert mgr.mode() == "local"
        ctx_a = await complete_turn(mgr, MODEL_A, system="A" * 9000)
        await mgr.flush_pending()
        clock.advance(10)
        ctx_b = await complete_turn(mgr, MODEL_B, system="B" * 9000)
        await mgr.flush_pending()
        assert {p.name for p in cache_dir.iterdir()} == {ctx_a.prefix.filename, ctx_b.prefix.filename}
        clock.advance(10)
        ctx_c = await complete_turn(mgr, MODEL_C, system="C" * 9000)
        await mgr.flush_pending()
        # A is the least recently used: its file is gone, B and C stay.
        assert {p.name for p in cache_dir.iterdir()} == {ctx_b.prefix.filename, ctx_c.prefix.filename}
        assert ctx_a.prefix.filename not in mgr._entries
        assert mgr.stats["evictions"] == 1
    asyncio.run(scenario())


def test_quota_lru_is_recency_not_fifo(tmp_path: Path) -> None:
    async def scenario() -> None:
        cfg = remote_cfg(tmp_path, slot_cache_max_files=2)
        http, cache_dir = make_local(cfg, tmp_path)
        mgr, _, clock = make_mgr(cfg, http=http)
        ctx_a = await complete_turn(mgr, MODEL_A, system="A" * 9000)
        await mgr.flush_pending()
        clock.advance(10)
        ctx_b = await complete_turn(mgr, MODEL_B, system="B" * 9000)
        await mgr.flush_pending()
        clock.advance(10)
        # Touch A through a restore: A becomes the most recently used.
        ctx_touch = mgr.prepare(MODEL_A, "v1/chat/completions",
                                make_payload(system="A" * 9000))
        await mgr.ensure_ready(MODEL_A, ctx_touch)       # model change B -> A
        assert ctx_touch.restored is True
        assert mgr._entries[ctx_a.prefix.filename].last_used_at == clock.now()
        mgr.abort(MODEL_A, ctx_touch)
        clock.advance(10)
        ctx_c = await complete_turn(mgr, MODEL_C, system="C" * 9000)
        await mgr.flush_pending()
        # B is older than A now: B is evicted even though A was saved first.
        assert {p.name for p in cache_dir.iterdir()} == {ctx_a.prefix.filename, ctx_c.prefix.filename}
        assert not (cache_dir / ctx_b.prefix.filename).exists()
    asyncio.run(scenario())


def test_quota_max_bytes_evicts_lru_and_rejects_oversized_single_file(tmp_path: Path) -> None:
    async def scenario() -> None:
        cfg = remote_cfg(tmp_path, slot_cache_max_files=10, slot_cache_max_bytes=10000)
        _http, cache_dir = make_local(cfg, tmp_path, size=4096)
        mgr, _, clock = make_mgr(cfg, http=_http)
        ctx_a = await complete_turn(mgr, MODEL_A, system="A" * 9000)
        await mgr.flush_pending()
        clock.advance(10)
        ctx_b = await complete_turn(mgr, MODEL_B, system="B" * 9000)
        await mgr.flush_pending()
        assert sum(e.size_bytes for e in mgr._entries.values()) == 8192
        clock.advance(10)
        ctx_c = await complete_turn(mgr, MODEL_C, system="C" * 9000)
        await mgr.flush_pending()
        # 3 * 4096 > 10000: A evicted, B + C fit.
        assert {p.name for p in cache_dir.iterdir()} == {ctx_b.prefix.filename, ctx_c.prefix.filename}
        assert mgr.stats["evictions"] == 1
        assert sum(e.size_bytes for e in mgr._entries.values()) == 8192
        _ = ctx_a

        # A single file larger than max_bytes is not kept at all.
        cfg2 = remote_cfg(tmp_path / "small", slot_cache_max_files=4, slot_cache_max_bytes=1000)
        _http2, cache_dir2 = make_local(cfg2, tmp_path / "small", size=4096)
        mgr2, _, _ = make_mgr(cfg2, http=_http2)
        ctx_big = await complete_turn(mgr2, MODEL_A, system="Z" * 9000)
        await mgr2.flush_pending()
        assert mgr2._entries == {}
        assert list(cache_dir2.iterdir()) == []
        assert mgr2.stats["evictions"] == 1
        _ = ctx_big
    asyncio.run(scenario())


def test_quota_remote_mode_evicts_index_without_local_dir(tmp_path: Path) -> None:
    async def scenario() -> None:
        cfg = remote_cfg(tmp_path, slot_cache_max_files=1,
                         slot_cache_evict_command=[sys.executable, "-c", "pass"])
        mgr, _http, clock = make_mgr(cfg)
        assert mgr.mode() == "remote"
        ctx_a = await complete_turn(mgr, MODEL_A, system="A" * 9000)
        await mgr.flush_pending()
        clock.advance(10)
        ctx_b = await complete_turn(mgr, MODEL_B, system="B" * 9000)
        await mgr.flush_pending()
        assert list(mgr._entries) == [ctx_b.prefix.filename]
        assert ctx_a.prefix.filename not in mgr._entries
        assert mgr.stats["evictions"] == 1
        # Persisted index reflects the eviction.
        raw = json.loads(Path(cfg.slot_cache_state_file).read_text(encoding="utf-8"))
        assert list(raw["entries"]) == [ctx_b.prefix.filename]
        await mgr.close()
    asyncio.run(scenario())


# --------------------------------------------------------------------------- #
# 6. fail-open: timeouts, backend errors, missing files
# --------------------------------------------------------------------------- #
def test_save_failure_status_error_and_timeout_never_raise(tmp_path: Path) -> None:
    async def scenario() -> None:
        # HTTP 500
        cfg = remote_cfg(tmp_path / "s500")
        http = FakeSlotHTTP()
        http.post_handler = lambda *a, **k: _respond(500, {"error": {"message": "boom"}})
        mgr, _, _ = make_mgr(cfg, http=http)
        await complete_turn(mgr, MODEL_A)
        await mgr.flush_pending()
        assert mgr.stats["save_failures"] == 1
        assert mgr.stats["saves"] == 0
        assert mgr._entries == {}

        # Transport error
        cfg2 = remote_cfg(tmp_path / "sconn")
        http2 = FakeSlotHTTP()

        async def raise_conn(*a: Any, **k: Any) -> httpx.Response:
            raise httpx.ConnectError("connection refused")

        http2.post_handler = raise_conn
        mgr2, _, _ = make_mgr(cfg2, http=http2)
        await complete_turn(mgr2, MODEL_A)
        await mgr2.flush_pending()
        assert mgr2.stats["save_failures"] == 1

        # Timeout (save_timeout_s = 0.05)
        cfg3 = remote_cfg(tmp_path / "stimeout", slot_cache_save_timeout_s=0.05)
        http3 = FakeSlotHTTP()

        async def slow(*a: Any, **k: Any) -> httpx.Response:
            await asyncio.sleep(2.0)
            return httpx.Response(200, json={"n_saved": 1})

        http3.post_handler = slow
        mgr3, _, _ = make_mgr(cfg3, http=http3)
        await complete_turn(mgr3, MODEL_A)
        t0 = time.monotonic()
        await mgr3.flush_pending()
        assert time.monotonic() - t0 < 1.0          # bounded, not 2 s
        assert mgr3.stats["save_failures"] == 1
        assert mgr3._entries == {}
    asyncio.run(scenario())


async def _respond(status: int, payload: Any) -> httpx.Response:
    return httpx.Response(status, json=payload)


def test_200_without_or_with_zero_counters_is_a_failure(tmp_path: Path) -> None:
    async def scenario() -> None:
        # Save: 200 empty / missing n_saved / n_saved = 0 -> failure, no phantom entry.
        for label, payload in [("empty", {}),
                               ("no_counter", {"id_slot": 0, "filename": "x"}),
                               ("zero", {"n_saved": 0, "n_written": 4096})]:
            cfg = remote_cfg(tmp_path / f"save-{label}")
            http = FakeSlotHTTP()
            http.post_handler = lambda url, params, body, p=payload: _respond(200, p)
            mgr, _, _ = make_mgr(cfg, http=http)
            await complete_turn(mgr, MODEL_A)
            await mgr.flush_pending()
            assert mgr.stats["saves"] == 0, label
            assert mgr.stats["save_failures"] == 1, label
            assert mgr._entries == {}, label
            assert mgr.last_save is None, label

        # A save reply with n_saved but no n_written is still a success; the size is estimated.
        cfg = remote_cfg(tmp_path / "save-est")
        http = FakeSlotHTTP()
        http.post_handler = lambda url, params, body: _respond(200, {"id_slot": 0, "n_saved": 3000})
        mgr, _, _ = make_mgr(cfg, http=http)
        await complete_turn(mgr, MODEL_A, prompt_tokens=3000)
        await mgr.flush_pending()
        assert mgr.stats["saves"] == 1 and mgr.stats["save_failures"] == 0
        entry = next(iter(mgr._entries.values()))
        assert entry.size_bytes == 3000 * cfg.slot_cache_estimated_bytes_per_token

        # Restore: 200 empty / zero n_restored -> failure counter, not warm, entry dropped.
        for label, payload in [("empty", {}), ("zero", {"n_restored": 0, "n_read": 10})]:
            cfg = remote_cfg(tmp_path / f"restore-{label}")
            http = FakeSlotHTTP()
            mgr, _, _ = make_mgr(cfg, http=http)
            await complete_turn(mgr, MODEL_A, prompt_tokens=3000, epoch=("w1", 1.0))
            await mgr.flush_pending()
            assert len(mgr._entries) == 1
            http.post_handler = lambda url, params, body, p=payload: _respond(200, p)
            ctx = mgr.prepare(MODEL_A, "v1/chat/completions", make_payload())
            await mgr.ensure_ready(MODEL_A, ctx, epoch=("w2", 2.0))
            assert ctx.restored is False, label
            assert mgr.stats["restores"] == 0, label
            assert mgr.stats["restore_failures"] == 1, label
            assert mgr._entries == {}, label       # dropped: not retried forever
            assert mgr.last_restore is None, label
    asyncio.run(scenario())


def test_restore_failure_and_timeout_never_raise(tmp_path: Path) -> None:
    async def scenario() -> None:
        cfg = remote_cfg(tmp_path / "missing")
        http = FakeSlotHTTP()
        mgr, _, _ = make_mgr(cfg, http=http)
        await complete_turn(mgr, MODEL_A)
        await mgr.flush_pending()
        # Cache file vanished on the card: llama-server answers 404.
        host = mgr
        host._http.post_handler = lambda *a, **k: _respond(404, {"error": {"message": "File Not Found"}})
        ctx = mgr.prepare(MODEL_A, "v1/chat/completions", make_payload())
        await mgr.ensure_ready(MODEL_A, ctx, epoch=("w2", 2.0))   # force cold same model
        assert ctx.restored is False
        assert mgr.stats["restore_failures"] == 1
        assert mgr._entries == {}                 # stale entry dropped
        # Next request does not retry a known-missing file.
        calls_before = len(http.calls)
        ctx2 = mgr.prepare(MODEL_A, "v1/chat/completions", make_payload())
        await mgr.ensure_ready(MODEL_A, ctx2, epoch=("w2", 2.0))
        assert len(http.calls) == calls_before
        mgr.after_response(MODEL_A, ctx2, prompt_tokens=3000, ok=True)
        await mgr.flush_pending()

        # Restore timeout: bounded and fail-open.
        cfg2 = remote_cfg(tmp_path / "timeout", slot_cache_restore_timeout_s=0.05)
        http2 = FakeSlotHTTP()
        mgr2, _, _ = make_mgr(cfg2, http=http2)
        await complete_turn(mgr2, MODEL_A)
        await mgr2.flush_pending()

        async def slow_restore(url: str, params: dict[str, Any], payload: dict[str, Any]) -> httpx.Response:
            if params.get("action") == "restore":
                await asyncio.sleep(2.0)
            return httpx.Response(200, json={"n_saved": 1, "n_written": 10})

        http2.post_handler = slow_restore
        ctx3 = mgr2.prepare(MODEL_A, "v1/chat/completions", make_payload())
        t0 = time.monotonic()
        await mgr2.ensure_ready(MODEL_A, ctx3, epoch=("w2", 2.0))
        assert time.monotonic() - t0 < 1.0
        assert ctx3.restored is False
        assert mgr2.stats["restore_failures"] == 1
        # Timeout is transient: the entry is kept for a later attempt.
        assert len(mgr2._entries) == 1
    asyncio.run(scenario())


def test_warmup_failure_fails_open_without_restore(tmp_path: Path) -> None:
    async def scenario() -> None:
        cfg = remote_cfg(tmp_path)
        http = FakeSlotHTTP()
        mgr, _, _ = make_mgr(cfg, http=http)
        await complete_turn(mgr, MODEL_A)
        await mgr.flush_pending()
        http.get_handler = lambda *a, **k: _respond(503, {"error": "model failed to load"})
        ctx = mgr.prepare(MODEL_A, "v1/chat/completions", make_payload())
        await mgr.ensure_ready(MODEL_A, ctx, epoch=("w2", 2.0))
        assert ctx.restored is False
        assert mgr.stats["warmup_failures"] == 1
        assert not [c for c in http.post_calls if c.params.get("action") == "restore"]
        assert len(mgr._entries) == 1             # entry kept, not the file's fault
    asyncio.run(scenario())


# --------------------------------------------------------------------------- #
# 7. configuration: disabled by default, disabled without slot_save_path
# --------------------------------------------------------------------------- #
def test_config_disabled_by_default_and_without_slot_save_path(tmp_path: Path) -> None:
    cfg = gateway.Config()
    assert cfg.slot_cache_enabled is False
    fake = FakeSlotHTTP()
    mgr = SlotCacheManager(cfg, http=fake)
    assert mgr.enabled is False and mgr.mode() == "disabled"
    assert mgr.prepare(MODEL_A, "v1/chat/completions", make_payload()) is None
    ctx = slot_cache.SlotContext(id=1, prefix=extract_prefix(MODEL_A, make_payload()))
    asyncio.run(mgr.ensure_ready(MODEL_A, ctx))
    mgr.after_response(MODEL_A, ctx, prompt_tokens=99999, ok=True)
    asyncio.run(mgr.flush_pending())
    assert fake.calls == []
    assert mgr.stats["saves"] == 0 and mgr._pending == {}
    assert mgr.snapshot()["enabled"] is False

    # enabled = true but no slot_save_path -> disabled.
    path = tmp_path / "no-path.toml"
    path.write_text('[slot_cache]\nenabled = true\n', encoding="utf-8")
    loaded = gateway.Config.load(str(path))
    assert loaded.slot_cache_enabled is True and loaded.slot_cache_path == ""
    assert SlotCacheManager(loaded, http=FakeSlotHTTP()).enabled is False

    # enabled = false with a path -> disabled.
    path2 = tmp_path / "off.toml"
    path2.write_text('[slot_cache]\nenabled = false\nslot_save_path = "/var/lib/bc250/slot-cache"\n',
                     encoding="utf-8")
    assert SlotCacheManager(gateway.Config.load(str(path2)), http=FakeSlotHTTP()).enabled is False

    # Full table parses into the real Config fields.
    path3 = tmp_path / "full.toml"
    path3.write_text(
        '[slot_cache]\n'
        'enabled = true\n'
        'slot_save_path = "/var/lib/bc250/slot-cache"\n'
        'state_file = "/tmp/index.json"\n'
        'min_prompt_tokens = 2500\n'
        'idle_delay_s = 12.5\n'
        'flush_timeout_s = 7.0\n'
        'restore_timeout_s = 6.0\n'
        'save_timeout_s = 45.0\n'
        'load_timeout_s = 150.0\n'
        'cold_after_idle_s = 50.0\n'
        'max_files = 3\n'
        'max_bytes = 1000000\n'
        'slot = 1\n'
        'evict_command = ["ssh", "card", "rm", "-f", "{path}"]\n'
        'estimated_bytes_per_token = 1024\n',
        encoding="utf-8")
    c3 = gateway.Config.load(str(path3))
    assert c3.slot_cache_enabled is True
    assert c3.slot_cache_path == "/var/lib/bc250/slot-cache"
    assert c3.slot_cache_state_file == "/tmp/index.json"
    assert c3.slot_cache_min_prompt_tokens == 2500
    assert c3.slot_cache_idle_delay_s == 12.5
    assert c3.slot_cache_flush_timeout_s == 7.0
    assert c3.slot_cache_restore_timeout_s == 6.0
    assert c3.slot_cache_save_timeout_s == 45.0
    assert c3.slot_cache_load_timeout_s == 150.0
    assert c3.slot_cache_cold_after_idle_s == 50.0
    assert c3.slot_cache_max_files == 3 and c3.slot_cache_max_bytes == 1000000
    assert c3.slot_cache_slot == 1
    assert c3.slot_cache_evict_command == ["ssh", "card", "rm", "-f", "{path}"]
    assert c3.slot_cache_estimated_bytes_per_token == 1024
    assert SlotCacheManager(c3, http=FakeSlotHTTP()).enabled is True


def test_prepare_only_participates_for_chat_completions(tmp_path: Path) -> None:
    cfg = remote_cfg(tmp_path)
    mgr, _, _ = make_mgr(cfg)
    payload = make_payload()
    assert mgr.prepare(MODEL_A, "v1/chat/completions", payload) is not None
    assert mgr.prepare(MODEL_A, "/v1/chat/completions", payload) is not None
    assert mgr.prepare(MODEL_A, "v1/completions", payload) is None
    assert mgr.prepare(MODEL_A, "v1/embeddings", {"model": MODEL_A, "input": "x"}) is None
    assert mgr.prepare(MODEL_A, "v1/models", None) is None


# --------------------------------------------------------------------------- #
# 8. proxy integration (streaming relay, FakeUpstream, TestClient)
# --------------------------------------------------------------------------- #
class RecordingUpstream:
    """Slice of httpx.AsyncClient the proxy touches; records order in events."""

    def __init__(self, events: list[Any], status_code: int = 200,
                 payload: bytes | None = None,
                 chunks: tuple[bytes, ...] = (b"data: hi\n\n",)) -> None:
        self.events = events
        self.status_code = status_code
        self.payload = payload if payload is not None else json.dumps(
            {"id": "cmpl-1", "usage": {"prompt_tokens": 3000, "completion_tokens": 2},
             "choices": [{"message": {"role": "assistant", "content": "ok"}}]}).encode()
        self.chunks = list(chunks)
        self.requests: list[tuple[str, str]] = []
        self.streams: list[tuple[str, str]] = []

    async def request(self, method: str, url: str, **kwargs: Any) -> httpx.Response:
        body = kwargs.get("content") or b""
        try:
            model = json.loads(body).get("model")
        except Exception:  # noqa: BLE001
            model = None
        self.requests.append((url, model))
        self.events.append(("upstream_request", url, model))
        return httpx.Response(self.status_code, content=self.payload,
                              request=httpx.Request(method, url))

    def stream(self, method: str, url: str, **kwargs: Any) -> RecordingStream:
        self.streams.append((url, None))
        self.events.append(("upstream_stream", url))
        return RecordingStream(self)

    async def get(self, url: str, **kwargs: Any) -> httpx.Response:
        return httpx.Response(200, content=b"{}", request=httpx.Request("GET", url))

    async def aclose(self) -> None:
        pass


class RecordingStream:
    def __init__(self, upstream: RecordingUpstream) -> None:
        self._upstream = upstream
        self._chunks = list(upstream.chunks)

    async def __aenter__(self) -> RecordingResponse:
        return RecordingResponse(self._upstream, self._chunks)

    async def __aexit__(self, *exc: object) -> bool:
        return False


class RecordingResponse:
    def __init__(self, upstream: RecordingUpstream, chunks: list[bytes]) -> None:
        self.status_code = upstream.status_code
        self._chunks = chunks

    async def aread(self) -> bytes:
        return b"upstream error"

    async def aiter_raw(self):
        for chunk in self._chunks:
            yield chunk


def make_proxy_gateway(tmp_path: Path, cfg: gateway.Config, upstream: RecordingUpstream,
                       slot_http: FakeSlotHTTP, clock: Clock) -> gateway.Gateway:
    gw = gateway.Gateway(cfg)
    gw._models_cache = {"data": [{"id": MODEL_A}, {"id": MODEL_B}, {"id": MODEL_C}]}
    gw.state = "ready"
    gw.ready_since = 1.0
    gw._client = upstream
    gw.slot_cache = SlotCacheManager(cfg, http=slot_http, now=clock.now, mono=clock.mono)
    return gw


def test_proxy_integration_restore_happens_before_upstream_request(tmp_path: Path) -> None:
    from fastapi.testclient import TestClient

    events: list[Any] = []
    clock = Clock()
    cfg = remote_cfg(tmp_path, slot_cache_idle_delay_s=60.0)   # timer never fires in test
    upstream = RecordingUpstream(events)
    slot_http = FakeSlotHTTP(events)
    gw = make_proxy_gateway(tmp_path, cfg, upstream, slot_http, clock)
    app = gateway.build_app(gw)
    payload_a = make_payload(model=MODEL_A)
    payload_b = make_payload(model=MODEL_B)

    with TestClient(app) as client:
        # 1. First A turn: served, candidate recorded, saved.
        r = client.post("/v1/chat/completions", json=payload_a)
        assert r.status_code == 200
        assert r.json()["choices"][0]["message"]["content"] == "ok"
        assert MODEL_A in gw.slot_cache._pending
        asyncio.run(gw.slot_cache.flush_pending())
        saves = [c for c in slot_http.post_calls if c.params.get("action") == "save"]
        assert len(saves) == 1 and saves[0].json["filename"].startswith(f"gw-{MODEL_A}-")

        # 2. B turn: swap, no restore for B (never saved), saved after response.
        events.clear()
        r = client.post("/v1/chat/completions", json=payload_b)
        assert r.status_code == 200
        assert not [e for e in events if e[0] == "slot_restore"]
        asyncio.run(gw.slot_cache.flush_pending())

        # 3. Back to A: swap -> restore POST strictly before the upstream request.
        events.clear()
        r = client.post("/v1/chat/completions", json=payload_a)
        assert r.status_code == 200
        kinds = [e[0] for e in events]
        assert kinds.index("slot_restore") < kinds.index("upstream_request")
        assert kinds[kinds.index("slot_restore") - 1] == "slot_get"   # warmup after swap
        restore_evt = next(e for e in events if e[0] == "slot_restore")
        assert restore_evt[1] == f"http://backend:8080/upstream/{MODEL_A}/slots/0"
        assert restore_evt[2] == saves[0].json["filename"]
        assert gw.slot_cache.stats["restores"] == 1
        assert gw.slot_cache.snapshot()["entries"]          # A + B indexed

        # /admin/status exposes the slot_cache block.
        status = client.get("/admin/status")
        assert status.status_code == 200
        data = status.json()
        assert "slot_cache" in data
        assert data["slot_cache"]["enabled"] is True
        assert data["slot_cache"]["stats"]["restores"] == 1
        assert data["slot_cache"]["last_restore"]["model"] == MODEL_A

    # Closing the manager flushes nothing new and closes the slot HTTP client.
    asyncio.run(gw.slot_cache.close())
    assert slot_http.closed is True
    asyncio.run(gw._client.aclose())


def test_proxy_non_2xx_and_other_endpoints_never_save(tmp_path: Path) -> None:
    from fastapi.testclient import TestClient

    events: list[Any] = []
    clock = Clock()
    cfg = remote_cfg(tmp_path, slot_cache_idle_delay_s=60.0)
    upstream = RecordingUpstream(events, status_code=500)
    slot_http = FakeSlotHTTP(events)
    gw = make_proxy_gateway(tmp_path, cfg, upstream, slot_http, clock)
    app = gateway.build_app(gw)
    with TestClient(app) as client:
        r = client.post("/v1/chat/completions", json=make_payload(model=MODEL_A))
        assert r.status_code == 500
        assert not gw.slot_cache._pending
        assert gw.slot_cache.stats["candidates"] == 0
        # Other endpoints are relayed untouched and never participate.
        r = client.post("/v1/embeddings", json={"model": MODEL_A, "input": "hello"})
        assert r.status_code == 500
        assert upstream.requests[-1][0].endswith("/v1/embeddings")
        assert gw.slot_cache.stats["candidates"] == 0
        assert slot_http.post_calls == []
    asyncio.run(gw._client.aclose())


def test_proxy_streaming_threads_slot_through_admission_and_saves_usage(tmp_path: Path) -> None:
    from fastapi.testclient import TestClient

    events: list[Any] = []
    clock = Clock()
    cfg = remote_cfg(tmp_path, slot_cache_idle_delay_s=60.0,
                     backend_slots=1, low_slots=1, park_timeout=5.0)
    chunks = (
        b'data: {"choices":[{"delta":{"content":"hi"}}]}\n\n',
        b'data: {"choices":[],"usage":{"prompt_tokens":4321,"completion_tokens":1}}\n\n',
        b"data: [DONE]\n\n",
    )
    upstream = RecordingUpstream(events, chunks=chunks)
    slot_http = FakeSlotHTTP(events)
    gw = make_proxy_gateway(tmp_path, cfg, upstream, slot_http, clock)
    app = gateway.build_app(gw)
    payload = make_payload(model=MODEL_A, stream=True)
    with TestClient(app) as client:
        r = client.post("/v1/chat/completions", json=payload)
        assert r.status_code == 200
        assert "hi" in r.text and "[DONE]" in r.text
        assert gw.sched.running == {"high": 0, "low": 0}      # ticket released
        assert gw.slot_cache.in_flight(MODEL_A) == 0
        assert MODEL_A in gw.slot_cache._pending
        assert gw.slot_cache._pending[MODEL_A].prompt_tokens == 4321
        asyncio.run(gw.slot_cache.flush_pending())
        saves = [c for c in slot_http.post_calls if c.params.get("action") == "save"]
        assert len(saves) == 1
    asyncio.run(gw._client.aclose())


def test_stream_relay_aborts_slot_on_upstream_error_and_early_close(tmp_path: Path) -> None:
    async def scenario() -> None:
        # Upstream 500 stream: abort, no candidate.
        events: list[Any] = []
        clock = Clock()
        cfg = remote_cfg(tmp_path / "err", slot_cache_idle_delay_s=60.0)
        upstream = RecordingUpstream(events, status_code=500)
        upstream.chunks = [b"should not reach"]
        slot_http = FakeSlotHTTP(events)
        gw = make_proxy_gateway(tmp_path / "err", cfg, upstream, slot_http, clock)
        payload = make_payload(model=MODEL_A)
        ctx = gw.slot_cache.prepare(MODEL_A, "v1/chat/completions", payload)
        out = [c async for c in proxy._stream_upstream(
            gw, "POST", "http://backend:8080/v1/chat/completions", {}, b"{}",
            model=MODEL_A, slot=ctx)]
        assert any(b"event: error" in c for c in out)
        assert gw.slot_cache.in_flight(MODEL_A) == 0
        assert not gw.slot_cache._pending
        assert gw.slot_cache.stats["candidates"] == 0

        # Client closes the generator after the first chunk: abort, no candidate.
        cfg2 = remote_cfg(tmp_path / "cut", slot_cache_idle_delay_s=60.0)
        upstream2 = RecordingUpstream(events, chunks=(
            b'data: {"choices":[{"delta":{"content":"partial"}}]}\n\n',
            b'data: {"usage":{"prompt_tokens":4000}}\n\n',
        ))
        slot_http2 = FakeSlotHTTP(events)
        gw2 = make_proxy_gateway(tmp_path / "cut", cfg2, upstream2, slot_http2, clock)
        ctx2 = gw2.slot_cache.prepare(MODEL_A, "v1/chat/completions", payload)
        agen = proxy._stream_upstream(
            gw2, "POST", "http://backend:8080/v1/chat/completions", {}, b"{}",
            model=MODEL_A, slot=ctx2)
        first = await agen.__anext__()
        assert b"partial" in first
        await agen.aclose()
        assert gw2.slot_cache.in_flight(MODEL_A) == 0
        assert not gw2.slot_cache._pending
        assert gw2.slot_cache.stats["candidates"] == 0
        await gw._client.aclose()
        await gw2._client.aclose()
    asyncio.run(scenario())


def test_stream_usage_tap_detects_prompt_tokens_from_real_relay(tmp_path: Path) -> None:
    async def scenario() -> None:
        events: list[Any] = []
        clock = Clock()
        cfg = remote_cfg(tmp_path, slot_cache_idle_delay_s=60.0)
        chunks = (
            b'data: {"choices":[{"delta":{"content":"hel"}}]}\n\n',
            b'data: {"choices":[],"usage":{"prompt_',
            b'tokens":5678,"completion_tokens":3}}\n\n',
            b"data: [DONE]\n\n",
        )
        upstream = RecordingUpstream(events, chunks=chunks)
        slot_http = FakeSlotHTTP(events)
        gw = make_proxy_gateway(tmp_path, cfg, upstream, slot_http, clock)
        payload = make_payload(model=MODEL_A)
        ctx = gw.slot_cache.prepare(MODEL_A, "v1/chat/completions", payload)
        out = [c async for c in proxy._stream_upstream(
            gw, "POST", "http://backend:8080/v1/chat/completions", {}, b"{}",
            model=MODEL_A, slot=ctx)]
        assert b"".join(out) == b"".join(chunks)      # byte-for-byte passthrough
        assert gw.slot_cache.in_flight(MODEL_A) == 0
        assert gw.slot_cache._pending[MODEL_A].prompt_tokens == 5678
        await gw.slot_cache.flush_pending()
        assert [c.params for c in slot_http.post_calls] == [{"action": "save"}]
        await gw._client.aclose()
    asyncio.run(scenario())


def test_slot_cache_exception_never_breaks_the_request(tmp_path: Path) -> None:
    """Even if the manager itself raises, the proxied request is served normally."""
    from fastapi.testclient import TestClient

    events: list[Any] = []
    clock = Clock()
    cfg = remote_cfg(tmp_path, slot_cache_idle_delay_s=60.0)
    upstream = RecordingUpstream(events)
    gw = make_proxy_gateway(tmp_path, cfg, upstream, FakeSlotHTTP(events), clock)

    class Exploding:
        def prepare(self, *a: Any, **k: Any) -> Any:
            raise RuntimeError("prepare boom")

        async def ensure_ready(self, *a: Any, **k: Any) -> None:
            raise RuntimeError("ensure_ready boom")

        def after_response(self, *a: Any, **k: Any) -> None:
            raise RuntimeError("after_response boom")

        def abort(self, *a: Any, **k: Any) -> None:
            raise RuntimeError("abort boom")

        async def close(self) -> None:
            return None

        def snapshot(self) -> dict[str, Any]:
            return {"enabled": False}

    gw.slot_cache = Exploding()  # type: ignore[assignment]
    app = gateway.build_app(gw)
    with TestClient(app) as client:
        r = client.post("/v1/chat/completions", json=make_payload(model=MODEL_A))
        assert r.status_code == 200
        assert r.json()["choices"][0]["message"]["content"] == "ok"
        status = client.get("/admin/status")
        assert status.status_code == 200
    asyncio.run(gw._client.aclose())
