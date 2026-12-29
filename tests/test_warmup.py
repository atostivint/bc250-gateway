"""Offline unit/integration tests for the post-wake warmup (ticket #416).

No sockets, no card: the upstream is an httpx.MockTransport, wake sequences are
scripted or answered by a fake /health, and every HTTP body sent by the gateway
is recorded so "no warmup was sent" is asserted, not assumed.
"""
from __future__ import annotations

import asyncio
import json
import pathlib
import sys
import time
import types
from typing import Any

import httpx

ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import gateway
from batch_api import BatchManager
from gateway import Config, Gateway
from warmup import WARMUP_STATES, WarmupManager

MODEL_A = "NVIDIA-Nemotron-3.5-Bolt-E4B-UD-Q4_K_XL"
MODEL_B = "Qwen3.6-35B-A3B-UD-IQ2_XXS"


def make_cfg(tmp_path: pathlib.Path, **overrides: Any) -> Config:
    values: dict[str, Any] = {
        "backend_url": "http://backend:8080",
        "models_cache": str(tmp_path / "models.json"),
        "keepawake_file": str(tmp_path / "keep-awake"),
    }
    values.update(overrides)
    return Config(**values)


def make_gw(tmp_path: pathlib.Path, **overrides: Any) -> Gateway:
    return Gateway(make_cfg(tmp_path, **overrides))


async def install_fake_wake(gw: Gateway) -> None:
    """A wake sequence that succeeds immediately without touching the plug."""
    async def _wake() -> bool:
        gw.last_wake_at = time.monotonic()
        return True

    gw._wake_sequence = _wake  # type: ignore[method-assign]


class Recorder:
    """MockTransport handler recording completion bodies and URL."""

    def __init__(self, handler: Any = None) -> None:
        self.handler = handler
        self.requests: list[dict[str, Any]] = []
        self.urls: list[str] = []

    async def __call__(self, request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content or b"{}")
        self.requests.append(body)
        self.urls.append(str(request.url))
        if self.handler is not None:
            return await self.handler(request, body)
        return httpx.Response(200, json={"choices": [{"message": {"content": "ok"}}]},
                              request=request)


def completion(model: str) -> dict[str, Any]:
    return {
        "id": "chatcmpl-test",
        "object": "chat.completion",
        "model": model,
        "choices": [{"index": 0, "message": {"role": "assistant", "content": "ok"},
                     "finish_reason": "stop"}],
    }


# --------------------------------------------------------------------------- #
# 1. configuration
# --------------------------------------------------------------------------- #
def test_config_warmup_disabled_by_default_and_example_loads(tmp_path: pathlib.Path) -> None:
    empty = tmp_path / "empty.toml"
    empty.write_text("", encoding="utf-8")
    cfg = Config.load(str(empty))
    assert cfg.warmup_enabled is False
    assert cfg.warmup_model == ""
    assert cfg.warmup_timeout_s == 180.0
    # No dedicated default_model exists: the fallback is cascade's daily-driver pack.
    assert cfg.resolved_warmup_model() == cfg.cascade_fast_model == MODEL_A
    mgr = WarmupManager(cfg)
    assert mgr.enabled is False
    assert mgr.state == "idle"
    assert mgr.model == MODEL_A

    example = Config.load(str(ROOT / "config.example.toml"))
    assert example.warmup_enabled is False
    assert example.warmup_model == ""
    assert WarmupManager(example).enabled is False


def test_config_warmup_parsing_and_fallback(tmp_path: pathlib.Path) -> None:
    explicit = tmp_path / "explicit.toml"
    explicit.write_text(
        "[warmup]\n"
        "enabled = true\n"
        'model = "  My-Model  "\n'
        "timeout_s = 42\n",
        encoding="utf-8",
    )
    cfg = Config.load(str(explicit))
    assert cfg.warmup_enabled is True
    assert cfg.warmup_model == "My-Model"
    assert cfg.warmup_timeout_s == 42.0
    assert cfg.resolved_warmup_model() == "My-Model"
    mgr = WarmupManager(cfg)
    assert mgr.enabled is True and mgr.model == "My-Model"

    fallback = tmp_path / "fallback.toml"
    fallback.write_text(
        "[cascade]\n"
        'fast_model = "Custom-Fast"\n'
        "[warmup]\n"
        "enabled = true\n"
        'model = "   "\n',
        encoding="utf-8",
    )
    cfg2 = Config.load(str(fallback))
    assert cfg2.warmup_enabled is True
    assert cfg2.warmup_model == ""
    assert cfg2.resolved_warmup_model() == "Custom-Fast"
    assert WarmupManager(cfg2).model == "Custom-Fast"


def test_config_warmup_invalid_values_are_ignored(tmp_path: pathlib.Path) -> None:
    bad_types = tmp_path / "bad-types.toml"
    bad_types.write_text(
        "[warmup]\n"
        'enabled = "yes"\n'
        "model = 123\n"
        'timeout_s = "soon"\n',
        encoding="utf-8",
    )
    cfg = Config.load(str(bad_types))
    assert cfg.warmup_enabled is False
    assert cfg.warmup_model == ""
    assert cfg.warmup_timeout_s == 180.0
    assert cfg.resolved_warmup_model() == MODEL_A

    clamped = tmp_path / "clamped.toml"
    clamped.write_text("[warmup]\nenabled = true\ntimeout_s = -5\n", encoding="utf-8")
    cfg_clamped = Config.load(str(clamped))
    assert cfg_clamped.warmup_enabled is True
    assert cfg_clamped.warmup_timeout_s == 1.0

    nan = tmp_path / "nan.toml"
    nan.write_text("[warmup]\nenabled = true\ntimeout_s = nan\n", encoding="utf-8")
    assert Config.load(str(nan)).warmup_timeout_s == 180.0

    boolean = tmp_path / "bool.toml"
    boolean.write_text("[warmup]\nenabled = true\ntimeout_s = true\n", encoding="utf-8")
    assert Config.load(str(boolean)).warmup_timeout_s == 180.0

    not_table = tmp_path / "not-table.toml"
    not_table.write_text('warmup = "nope"\n', encoding="utf-8")
    cfg_nt = Config.load(str(not_table))
    assert cfg_nt.warmup_enabled is False
    assert cfg_nt.warmup_model == ""

    no_model = tmp_path / "no-model.toml"
    no_model.write_text(
        '[cascade]\nfast_model = ""\n[warmup]\nenabled = true\nmodel = ""\n',
        encoding="utf-8",
    )
    cfg_nm = Config.load(str(no_model))
    assert cfg_nm.resolved_warmup_model() == ""
    assert cfg_nm.warmup_enabled is False
    assert WarmupManager(cfg_nm).enabled is False


# --------------------------------------------------------------------------- #
# 2. wake -> warmup behaviour
# --------------------------------------------------------------------------- #
async def test_disabled_by_default_sends_nothing_on_wake(tmp_path: pathlib.Path) -> None:
    gw = make_gw(tmp_path)
    rec = Recorder()
    gw._client = httpx.AsyncClient(transport=httpx.MockTransport(rec))
    try:
        await install_fake_wake(gw)
        gw.state = "asleep"
        assert await gw.ensure_ready() is True
        await asyncio.sleep(0.05)
        assert gw.state == "ready"
        assert rec.requests == []
        snap = gw.warmup.snapshot()
        assert snap["enabled"] is False
        assert snap["state"] == "idle"
        assert snap["stats"] == {"starts": 0, "done": 0, "skipped": 0,
                                 "cancelled": 0, "errors": 0}
        assert snap["model"] is None or isinstance(snap["model"], str)
        # The snapshot stays JSON-serialisable and uses the documented states.
        json.dumps(snap)
        assert snap["state"] in WARMUP_STATES
    finally:
        await gw.warmup.close()
        await gw._client.aclose()


async def test_wake_without_request_warms_model_with_max_tokens_one(tmp_path: pathlib.Path) -> None:
    gw = make_gw(tmp_path, warmup_enabled=True)      # empty model -> fallback pack
    rec = Recorder()
    gw._client = httpx.AsyncClient(transport=httpx.MockTransport(rec))
    try:
        await install_fake_wake(gw)
        gw.state = "asleep"
        assert await gw.ensure_ready() is True
        assert gw.state == "ready"
        task = gw.warmup._task
        assert task is not None
        await asyncio.wait_for(asyncio.shield(task), 5.0)

        assert rec.urls == ["http://backend:8080/v1/chat/completions"]
        [body] = rec.requests
        assert body["model"] == MODEL_A
        assert body["max_tokens"] == 1
        assert body["stream"] is False
        assert body["messages"] == [{"role": "user", "content": "hi"}]
        snap = gw.warmup.snapshot()
        assert snap["enabled"] is True
        assert snap["model"] == MODEL_A
        assert snap["state"] == "done"
        assert snap["last_reason"] == "ok"
        assert snap["last_error"] is None
        assert snap["stats"]["starts"] == 1 and snap["stats"]["done"] == 1
        assert snap["last_duration_s"] is not None
        assert snap["last_finished_at"] is not None
        # Not a user request: no queue slot, no active request, idle clock untouched.
        assert gw.active_requests == 0
        assert gw.active_models == {}
        assert gw.sched.snapshot()["waiting_high"] == 0
        assert gw.sched.snapshot()["waiting_low"] == 0
        assert gw.sched.snapshot()["running_high"] == 0
        assert gw.sched.snapshot()["running_low"] == 0
        assert gw.sched.running_by_model() == {}
        assert gw.last_real_request == 0.0
        assert gw.sched.loaded_model == MODEL_A
    finally:
        await gw.warmup.close()
        await gw._client.aclose()


async def test_wake_targeted_at_another_model_does_not_warm(tmp_path: pathlib.Path) -> None:
    gw = make_gw(tmp_path, warmup_enabled=True, warmup_model=MODEL_A)
    rec = Recorder()
    gw._client = httpx.AsyncClient(transport=httpx.MockTransport(rec))
    try:
        await install_fake_wake(gw)
        gw.state = "asleep"
        assert await gw.ensure_ready(MODEL_B) is True
        await asyncio.sleep(0.05)
        assert rec.requests == []
        snap = gw.warmup.snapshot()
        assert snap["state"] == "skipped"
        assert snap["last_reason"] == "wake_targeted"
        assert snap["stats"]["starts"] == 0
        assert snap["stats"]["skipped"] == 1
    finally:
        await gw.warmup.close()
        await gw._client.aclose()


async def test_proxy_request_for_model_b_waking_does_not_trigger_warmup(
        tmp_path: pathlib.Path) -> None:
    gw = make_gw(tmp_path, warmup_enabled=True, warmup_model=MODEL_A)
    posts: list[dict[str, Any]] = []

    async def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/health":
            return httpx.Response(200, json={"status": "ok"}, request=request)
        body = json.loads(request.content or b"{}")
        posts.append(body)
        return httpx.Response(200, json=completion(body.get("model", "")), request=request)

    gw._client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    gw.state = "asleep"
    app = gateway.build_app(gw)
    try:
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app),
                                     base_url="http://gateway") as client:
            response = await client.post("/v1/chat/completions",
                                         json={"model": MODEL_B, "messages": []})
        await asyncio.sleep(0.05)
        assert response.status_code == 200, response.text
        assert [b["model"] for b in posts] == [MODEL_B]
        snap = gw.warmup.snapshot()
        assert snap["enabled"] is True
        assert snap["state"] == "skipped"
        assert snap["last_reason"] == "wake_targeted"
        assert snap["stats"]["starts"] == 0 and snap["stats"]["skipped"] == 1
        assert gw.wakes == 1
        assert gw.active_models == {}
        assert gw.active_requests == 0
    finally:
        await gw.warmup.close()
        await gw._client.aclose()


async def test_warmup_http_error_is_non_blocking_and_not_retried(
        tmp_path: pathlib.Path) -> None:
    async def handler(request: httpx.Request, body: dict[str, Any]) -> httpx.Response:
        return httpx.Response(503, json={"error": "loading"}, request=request)

    gw = make_gw(tmp_path, warmup_enabled=True, warmup_model=MODEL_A)
    rec = Recorder(handler)
    gw._client = httpx.AsyncClient(transport=httpx.MockTransport(rec))
    try:
        await install_fake_wake(gw)
        gw.state = "asleep"
        assert await gw.ensure_ready() is True
        assert gw.state == "ready" and gw.wakes == 1
        task = gw.warmup._task
        assert task is not None
        await asyncio.wait_for(asyncio.shield(task), 5.0)
        snap = gw.warmup.snapshot()
        assert snap["state"] == "error"
        assert snap["last_reason"] == "status_error"
        assert snap["last_error"] == "status 503"
        assert snap["stats"]["errors"] == 1 and snap["stats"]["starts"] == 1
        assert gw.state == "ready" and gw.wakes == 1
        await asyncio.sleep(0.05)
        assert len(rec.requests) == 1, "a failed warmup is never retried in a loop"
        assert gw.warmup.snapshot()["state"] == "error"
    finally:
        await gw.warmup.close()
        await gw._client.aclose()


async def test_warmup_transport_error_is_recorded(tmp_path: pathlib.Path) -> None:
    async def handler(request: httpx.Request, body: dict[str, Any]) -> httpx.Response:
        raise httpx.ConnectError("refused", request=request)

    gw = make_gw(tmp_path, warmup_enabled=True, warmup_model=MODEL_A)
    rec = Recorder(handler)
    gw._client = httpx.AsyncClient(transport=httpx.MockTransport(rec))
    try:
        await install_fake_wake(gw)
        gw.state = "asleep"
        assert await gw.ensure_ready() is True
        task = gw.warmup._task
        await asyncio.wait_for(asyncio.shield(task), 5.0)
        snap = gw.warmup.snapshot()
        assert snap["state"] == "error"
        assert snap["last_reason"] == "transport_error"
        assert "ConnectError" in (snap["last_error"] or "")
        assert gw.state == "ready" and gw.wakes == 1
        assert len(rec.requests) == 1
    finally:
        await gw.warmup.close()
        await gw._client.aclose()


async def test_warmup_timeout_is_non_blocking_and_recorded(tmp_path: pathlib.Path) -> None:
    async def handler(request: httpx.Request, body: dict[str, Any]) -> httpx.Response:
        await asyncio.sleep(10)
        return httpx.Response(200, json={"choices": []}, request=request)

    gw = make_gw(tmp_path, warmup_enabled=True, warmup_model=MODEL_A,
                 warmup_timeout_s=0.05)
    rec = Recorder(handler)
    gw._client = httpx.AsyncClient(transport=httpx.MockTransport(rec))
    try:
        await install_fake_wake(gw)
        gw.state = "asleep"
        started = time.monotonic()
        assert await gw.ensure_ready() is True
        assert time.monotonic() - started < 0.5, "the wake must not wait for the warmup"
        task = gw.warmup._task
        await asyncio.wait_for(asyncio.shield(task), 3.0)
        snap = gw.warmup.snapshot()
        assert snap["state"] == "error"
        assert snap["last_reason"] == "timeout"
        assert "timeout" in (snap["last_error"] or "")
        assert snap["stats"]["errors"] == 1
        assert gw.state == "ready" and gw.wakes == 1
        assert len(rec.requests) == 1
    finally:
        await gw.warmup.close()
        await gw._client.aclose()


# --------------------------------------------------------------------------- #
# 3. preemption / cancellation
# --------------------------------------------------------------------------- #
def slow_recorder() -> tuple[Recorder, asyncio.Event, asyncio.Event]:
    started = asyncio.Event()
    dropped = asyncio.Event()

    async def handler(request: httpx.Request, body: dict[str, Any]) -> httpx.Response:
        started.set()
        try:
            await asyncio.sleep(30)
        except asyncio.CancelledError:
            dropped.set()
            raise
        return httpx.Response(200, json={"choices": []}, request=request)

    return Recorder(handler), started, dropped


class GatedWarmup:
    """Warmup handler whose cancellation only completes when `release` is set.

    Lets a test observe whether the caller really waited for the cancelled task
    to unwind (it cannot finish by accident through unrelated sleeps), and in
    which order the pool close happened relative to the task's real end.
    """

    def __init__(self) -> None:
        self.started = asyncio.Event()
        self.cancelled_seen = asyncio.Event()
        self.release = asyncio.Event()
        self.dropped = asyncio.Event()
        self.order: list[str] = []
        self.requests: list[dict[str, Any]] = []

    async def handler(self, request: httpx.Request) -> httpx.Response:
        self.requests.append(json.loads(request.content or b"{}"))
        self.started.set()
        try:
            await asyncio.sleep(30)
        except asyncio.CancelledError:
            self.order.append("cancelled_seen")
            self.cancelled_seen.set()
            await self.release.wait()
            self.order.append("dropped")
            self.dropped.set()
            raise
        return httpx.Response(200, json={"choices": []}, request=request)


class TrackingClient(httpx.AsyncClient):
    """AsyncClient recording whether the warmup had really dropped at aclose()."""

    def __init__(self, *args: Any, gated: GatedWarmup, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self._gated = gated

    async def aclose(self) -> None:
        self._gated.order.append(
            "aclose_after_drop" if self._gated.dropped.is_set() else "aclose_before_drop")
        await super().aclose()


async def test_other_model_request_cancels_warmup(tmp_path: pathlib.Path) -> None:
    gw = make_gw(tmp_path, warmup_enabled=True, warmup_model=MODEL_A, warmup_timeout_s=30.0)
    rec, started, dropped = slow_recorder()
    gw._client = httpx.AsyncClient(transport=httpx.MockTransport(rec))
    try:
        await install_fake_wake(gw)
        gw.state = "asleep"
        assert await gw.ensure_ready() is True
        await asyncio.wait_for(started.wait(), 2.0)
        assert gw.warmup.state == "in_progress"
        assert gw.warmup.snapshot()["elapsed_s"] is not None

        assert gw.warmup.on_request(MODEL_B, "low") is True
        assert gw.warmup.state == "cancelled"
        assert gw.warmup.last_reason == "other_model_request"
        assert gw.warmup.stats["cancelled"] == 1
        await asyncio.sleep(0.05)
        assert dropped.is_set(), "the warmup HTTP request must be dropped"
        await asyncio.sleep(0.05)
        assert len(rec.requests) == 1, "no retry after cancellation"
        assert gw.warmup.state == "cancelled"
        assert gw.state == "ready"
    finally:
        await gw.warmup.close()
        await gw._client.aclose()


async def test_high_priority_request_preempts_warmup_even_same_model(
        tmp_path: pathlib.Path) -> None:
    gw = make_gw(tmp_path, warmup_enabled=True, warmup_model=MODEL_A, warmup_timeout_s=30.0)
    rec, started, _dropped = slow_recorder()
    gw._client = httpx.AsyncClient(transport=httpx.MockTransport(rec))
    try:
        await install_fake_wake(gw)
        gw.state = "asleep"
        assert await gw.ensure_ready() is True
        await asyncio.wait_for(started.wait(), 2.0)
        assert gw.warmup.on_request(MODEL_A, "high") is True
        assert gw.warmup.state == "cancelled"
        assert gw.warmup.last_reason == "high_priority_request"
        await asyncio.sleep(0.05)
        assert gw.warmup.on_request(MODEL_B, "low") is False, "already cancelled"
        assert gw.warmup.stats["cancelled"] == 1
    finally:
        await gw.warmup.close()
        await gw._client.aclose()


async def test_low_priority_request_for_warmup_model_keeps_it_running(
        tmp_path: pathlib.Path) -> None:
    gw = make_gw(tmp_path, warmup_enabled=True, warmup_model=MODEL_A, warmup_timeout_s=30.0)
    rec, started, dropped = slow_recorder()
    gw._client = httpx.AsyncClient(transport=httpx.MockTransport(rec))
    try:
        await install_fake_wake(gw)
        gw.state = "asleep"
        assert await gw.ensure_ready() is True
        await asyncio.wait_for(started.wait(), 2.0)
        assert gw.warmup.on_request(MODEL_A, "low") is False
        assert gw.warmup.state == "in_progress"
        assert not dropped.is_set()
        # Shutdown abandons it cleanly instead of leaking the task.
        await gw.warmup.close()
        assert gw.warmup.state == "cancelled"
        assert gw.warmup.last_reason == "shutdown"
        assert dropped.is_set()
        await gw.warmup.close()          # idempotent, never raises
    finally:
        await gw._client.aclose()


async def test_proxy_request_for_other_model_cancels_running_warmup(
        tmp_path: pathlib.Path) -> None:
    gw = make_gw(tmp_path, warmup_enabled=True, warmup_model=MODEL_A, warmup_timeout_s=30.0)
    warm_started = asyncio.Event()
    warm_dropped = asyncio.Event()
    warm_posts: list[dict[str, Any]] = []
    user_posts: list[dict[str, Any]] = []

    async def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/health":
            return httpx.Response(200, json={"status": "ok"}, request=request)
        body = json.loads(request.content or b"{}")
        if body.get("model") == MODEL_A and body.get("max_tokens") == 1:
            warm_posts.append(body)
            warm_started.set()
            try:
                await asyncio.sleep(30)
            except asyncio.CancelledError:
                warm_dropped.set()
                raise
            return httpx.Response(200, json=completion(MODEL_A), request=request)
        user_posts.append(body)
        return httpx.Response(200, json=completion(body.get("model", "")), request=request)

    gw._client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    gw.state = "asleep"
    app = gateway.build_app(gw)
    try:
        # Untargeted wake -> warmup in progress.
        assert await gw.ensure_ready() is True
        await asyncio.wait_for(warm_started.wait(), 2.0)
        assert gw.warmup.state == "in_progress"
        started = time.monotonic()
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app),
                                     base_url="http://gateway") as client:
            response = await client.post(
                "/v1/chat/completions",
                headers={"X-BC250-Priority": "low"},
                json={"model": MODEL_B, "messages": [{"role": "user", "content": "hi"}]},
            )
        elapsed = time.monotonic() - started
        assert response.status_code == 200, response.text
        assert response.json()["model"] == MODEL_B
        assert elapsed < 2.0, "the user request is never held behind the warmup"
        assert gw.warmup.state == "cancelled"
        assert gw.warmup.last_reason == "other_model_request"
        assert [b["model"] for b in user_posts] == [MODEL_B]
        assert len(warm_posts) == 1
        await asyncio.sleep(0.05)
        assert warm_dropped.is_set()
        assert len(warm_posts) == 1, "no further warmup attempt"
        assert gw.active_models == {}
        assert gw.active_requests == 0
    finally:
        await gw.warmup.close()
        await gw._client.aclose()


async def test_skip_reasons_when_wake_is_not_eligible(tmp_path: pathlib.Path) -> None:
    gw = make_gw(tmp_path, warmup_enabled=True, warmup_model=MODEL_A)
    rec = Recorder()
    gw._client = httpx.AsyncClient(transport=httpx.MockTransport(rec))
    try:
        gw.state = "ready"
        gw.active_models[MODEL_B] = 1
        assert gw.warmup.maybe_start(gw) is False
        assert gw.warmup.snapshot()["state"] == "skipped"
        assert gw.warmup.snapshot()["last_reason"] == "other_model_active"
        gw.active_models.clear()

        gw.active_requests = 1
        assert gw.warmup.maybe_start(gw) is False
        assert gw.warmup.snapshot()["last_reason"] == "other_request_active"
        gw.active_requests = 0

        gw.speech_running = True
        assert gw.warmup.maybe_start(gw) is False
        assert gw.warmup.snapshot()["last_reason"] == "speech_active"
        gw.speech_running = False

        gw.maintenance.enable("test", 60.0)
        assert gw.warmup.maybe_start(gw) is False
        assert gw.warmup.snapshot()["last_reason"] == "maintenance"
        gw.maintenance.disable()

        assert gw.warmup.maybe_start(gw, wake_model=MODEL_B) is False
        assert gw.warmup.snapshot()["last_reason"] == "wake_targeted"

        await asyncio.sleep(0.05)
        assert rec.requests == []
        snap = gw.warmup.snapshot()
        assert snap["stats"]["starts"] == 0
        assert snap["stats"]["skipped"] == 5
    finally:
        await gw.warmup.close()
        await gw._client.aclose()


# --------------------------------------------------------------------------- #
# 4. /admin/status and /metrics exposure
# --------------------------------------------------------------------------- #
async def test_admin_status_and_metrics_expose_warmup(tmp_path: pathlib.Path) -> None:
    gw = make_gw(tmp_path, warmup_enabled=True, warmup_model=MODEL_A)
    rec = Recorder()
    gw._client = httpx.AsyncClient(transport=httpx.MockTransport(rec))
    try:
        gw.state = "ready"
        gw.ready_since = time.monotonic()
        gw.last_real_request = gw.ready_since
        assert gw.warmup.maybe_start(gw) is True
        task = gw.warmup._task
        assert task is not None
        await asyncio.wait_for(asyncio.shield(task), 5.0)
        app = gateway.build_app(gw)
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app),
                                     base_url="http://gateway") as client:
            status = await client.get("/admin/status")
            metrics = await client.get("/metrics")
        assert status.status_code == 200, status.text
        data = status.json()
        snap = data["warmup"]
        assert snap["enabled"] is True
        assert snap["model"] == MODEL_A
        assert snap["state"] == "done"
        assert snap["last_reason"] == "ok"
        assert snap["last_error"] is None
        assert snap["stats"] == {"starts": 1, "done": 1, "skipped": 0,
                                 "cancelled": 0, "errors": 0}
        assert snap["last_duration_s"] is not None
        assert snap["last_finished_at"] is not None
        assert snap["timeout_s"] == 180.0
        text = metrics.text
        assert "bc250_gateway_warmup_enabled 1" in text
        assert 'bc250_gateway_warmup_state{state="done"} 1' in text
        assert 'bc250_gateway_warmup_state{state="in_progress"} 0' in text
        assert 'bc250_gateway_warmup_runs_total{outcome="done"} 1' in text
        assert 'bc250_gateway_warmup_runs_total{outcome="cancelled"} 0' in text
        assert "bc250_gateway_warmup_starts_total 1" in text
        assert "bc250_gateway_warmup_last_duration_seconds" in text
    finally:
        await gw.warmup.close()
        await gw._client.aclose()


async def test_admin_wake_with_model_skips_warmup_and_prewarms_that_model(
        tmp_path: pathlib.Path) -> None:
    gw = make_gw(tmp_path, warmup_enabled=True, warmup_model=MODEL_A)
    posts: list[dict[str, Any]] = []

    async def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/health":
            return httpx.Response(200, json={"status": "ok"}, request=request)
        body = json.loads(request.content or b"{}")
        posts.append(body)
        return httpx.Response(200, json=completion(body.get("model", "")), request=request)

    gw._client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    gw.state = "asleep"
    app = gateway.build_app(gw)
    try:
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app),
                                     base_url="http://gateway") as client:
            response = await client.post("/admin/wake?model=" + MODEL_B)
        await asyncio.sleep(0.05)
        assert response.status_code == 200, response.text
        assert [b["model"] for b in posts] == [MODEL_B]
        snap = gw.warmup.snapshot()
        assert snap["state"] == "skipped"
        assert snap["last_reason"] == "wake_targeted"
        assert snap["stats"]["starts"] == 0
    finally:
        await gw.warmup.close()
        await gw._client.aclose()

# --------------------------------------------------------------------------- #
# 5. review findings: batch path, maintenance/sleep, speech, guard
# --------------------------------------------------------------------------- #
def _batch_line(custom_id: str, model: str) -> dict[str, Any]:
    return {
        "custom_id": custom_id,
        "method": "POST",
        "url": "/v1/chat/completions",
        "body": {"model": model, "messages": [{"role": "user", "content": "x"}]},
    }


def _make_batch_manager(tmp_path: pathlib.Path, gw: Gateway,
                        cfg: Config) -> BatchManager:
    return BatchManager(tmp_path / "batch", gw, cfg,
                        lambda request: object(), gateway.apply_reasoning_defaults)


def _start_batch(manager: BatchManager, batch_id: str, items: list[dict[str, Any]]) -> None:
    content = ("\n".join(json.dumps(item) for item in items) + "\n").encode("utf-8")
    file_id = manager.create_file("in.jsonl", "batch", content)["id"]
    now = int(time.time())
    manager._save_batch(
        batch_id,
        {
            "id": batch_id,
            "object": "batch",
            "status": "in_progress",
            "endpoint": "/v1/chat/completions",
            "completion_window": "24h",
            "input_file_id": file_id,
            "output_file_id": None,
            "error_file_id": None,
            "created_at": now,
            "in_progress_at": now,
            "completed_at": None,
            "request_counts": {"total": len(items), "completed": 0, "failed": 0},
        },
    )


async def test_batch_wake_for_other_model_does_not_warm_default(
        tmp_path: pathlib.Path) -> None:
    """Finding 1: a batch waking for MODEL_B must never warm the default model."""
    gw = make_gw(tmp_path, warmup_enabled=True, warmup_model=MODEL_A)
    posts: list[dict[str, Any]] = []
    active_at_post: list[dict[str | None, int]] = []

    async def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/health":
            return httpx.Response(200, json={"status": "ok"}, request=request)
        body = json.loads(request.content or b"{}")
        posts.append(body)
        if body.get("model") == MODEL_B:
            active_at_post.append(dict(gw.active_models))
        return httpx.Response(200, json=completion(body.get("model", "")), request=request)

    gw._client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    gw.state = "asleep"
    manager = _make_batch_manager(tmp_path, gw, gw.cfg)
    _start_batch(manager, "batch_warm_b", [_batch_line("row1", MODEL_B)])
    try:
        await asyncio.wait_for(manager._run("batch_warm_b"), 5.0)
        await asyncio.sleep(0.05)
        meta = manager._load_batch("batch_warm_b")
        assert meta is not None and meta["status"] == "completed"
        assert meta["request_counts"] == {"total": 1, "completed": 1, "failed": 0}
        assert [p["model"] for p in posts] == [MODEL_B]
        assert all(p.get("max_tokens") != 1 for p in posts), "no warmup POST for MODEL_A"
        assert active_at_post == [{MODEL_B: 1}]
        snap = gw.warmup.snapshot()
        assert snap["state"] == "skipped"
        assert snap["last_reason"] == "wake_targeted"
        assert snap["stats"]["starts"] == 0 and snap["stats"]["done"] == 0
        assert gw.wakes == 1
        assert gw.active_models == {}
        assert gw.active_requests == 0
    finally:
        await gw.warmup.close()
        await gw._client.aclose()


async def test_batch_line_cancels_running_warmup(tmp_path: pathlib.Path) -> None:
    """Finding 1: a batch line arriving during a warmup preempts it immediately."""
    gw = make_gw(tmp_path, warmup_enabled=True, warmup_model=MODEL_A,
                 warmup_timeout_s=30.0)
    warm_started = asyncio.Event()
    warm_dropped = asyncio.Event()
    posts: list[dict[str, Any]] = []

    async def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/health":
            return httpx.Response(200, json={"status": "ok"}, request=request)
        body = json.loads(request.content or b"{}")
        posts.append(body)
        if body.get("model") == MODEL_A and body.get("max_tokens") == 1:
            warm_started.set()
            try:
                await asyncio.sleep(30)
            except asyncio.CancelledError:
                warm_dropped.set()
                raise
            return httpx.Response(200, json=completion(MODEL_A), request=request)
        return httpx.Response(200, json=completion(body.get("model", "")), request=request)

    gw._client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    gw.state = "ready"
    gw.ready_since = time.monotonic()
    gw.last_real_request = gw.ready_since
    manager = _make_batch_manager(tmp_path, gw, gw.cfg)
    _start_batch(manager, "batch_cancel_warm", [_batch_line("r1", MODEL_B)])
    try:
        assert gw.warmup.maybe_start(gw) is True
        await asyncio.wait_for(warm_started.wait(), 2.0)
        assert gw.warmup.state == "in_progress"
        await asyncio.wait_for(manager._run("batch_cancel_warm"), 5.0)
        await asyncio.sleep(0.05)
        assert gw.warmup.state == "cancelled"
        assert gw.warmup.last_reason == "other_model_request"
        assert gw.warmup.stats["cancelled"] == 1
        assert warm_dropped.is_set()
        assert [p["model"] for p in posts] == [MODEL_A, MODEL_B]
        assert gw.active_models == {}
        assert gw.active_requests == 0
        meta = manager._load_batch("batch_cancel_warm")
        assert meta is not None and meta["status"] == "completed"
    finally:
        await gw.warmup.close()
        await gw._client.aclose()


async def test_maintenance_cancels_inflight_warmup(tmp_path: pathlib.Path) -> None:
    """Finding 2: enabling maintenance abandons a running warmup, no stray error."""
    gw = make_gw(tmp_path, warmup_enabled=True, warmup_model=MODEL_A,
                 warmup_timeout_s=30.0)
    rec, started, dropped = slow_recorder()
    gw._client = httpx.AsyncClient(transport=httpx.MockTransport(rec))
    try:
        gw.state = "ready"
        gw.ready_since = time.monotonic()
        gw.last_real_request = gw.ready_since
        assert gw.warmup.maybe_start(gw) is True
        await asyncio.wait_for(started.wait(), 2.0)
        gw.enable_maintenance("upgrade", 60.0)
        assert gw.maintenance.enabled is True
        assert gw.warmup.state == "cancelled"
        assert gw.warmup.last_reason == "maintenance"
        assert gw.warmup.snapshot()["last_error"] is None
        assert gw.warmup.stats["cancelled"] == 1
        await asyncio.sleep(0.05)
        assert dropped.is_set()
        await asyncio.sleep(0.05)
        assert gw.warmup.state == "cancelled"
        assert gw.warmup.snapshot()["last_error"] is None
        assert gw.warmup.stats["errors"] == 0
        assert len(rec.requests) == 1
    finally:
        await gw.warmup.close()
        await gw._client.aclose()


async def test_sleep_cancels_inflight_warmup_before_recycling_pool(
        tmp_path: pathlib.Path) -> None:
    """Sleep waits for the cancelled warmup task to really end before recycling."""
    gw = make_gw(tmp_path, warmup_enabled=True, warmup_model=MODEL_A,
                 warmup_timeout_s=30.0, idle_timeout=1.0, min_uptime=0.0,
                 down_timeout=0.1, plug_off_grace=0.1, shutdown_enabled=True)
    gated = GatedWarmup()
    old_client = TrackingClient(transport=httpx.MockTransport(gated.handler), gated=gated)
    gw._client = old_client

    async def never_healthy() -> bool:
        return False

    gw.healthy = never_healthy  # type: ignore[method-assign]
    try:
        gw.state = "ready"
        gw.ready_since = time.monotonic() - 3600.0
        gw.last_real_request = gw.ready_since
        assert gw.warmup.maybe_start(gw) is True
        await asyncio.wait_for(gated.started.wait(), 2.0)
        sleep_task = asyncio.create_task(gw.sleep_backend())
        await asyncio.wait_for(gated.cancelled_seen.wait(), 2.0)
        await asyncio.sleep(0.05)
        # The sleep sequence is over its own awaits, yet the pool must still be
        # open: the cancelled task has not finished unwinding.
        assert not sleep_task.done(), "sleep returned before the warmup task ended"
        assert gated.order == ["cancelled_seen"], gated.order
        assert not any(entry.startswith("aclose") for entry in gated.order)
        gated.release.set()
        assert await asyncio.wait_for(sleep_task, 2.0) is True
        assert gated.order == ["cancelled_seen", "dropped", "aclose_after_drop"], gated.order
        assert gw.state == "asleep"
        assert gw.warmup.state == "cancelled"
        assert gw.warmup.last_reason == "sleep"
        assert gw.warmup.snapshot()["last_error"] is None
        assert gw.warmup.stats["errors"] == 0
        assert gated.dropped.is_set()
        assert old_client.is_closed
        assert gw._client is not old_client
        assert len(gated.requests) == 1
    finally:
        gated.release.set()
        await gw.warmup.close()
        await gw._client.aclose()


async def test_note_backend_error_cancels_warmup_and_waits_before_recycling(
        tmp_path: pathlib.Path) -> None:
    """note_backend_error -> asleep waits for the cancelled warmup before recycle."""
    gw = make_gw(tmp_path, warmup_enabled=True, warmup_model=MODEL_A,
                 warmup_timeout_s=30.0)
    gated = GatedWarmup()
    old_client = TrackingClient(transport=httpx.MockTransport(gated.handler), gated=gated)
    gw._client = old_client

    async def never_healthy() -> bool:
        return False

    gw.healthy = never_healthy  # type: ignore[method-assign]
    try:
        gw.state = "ready"
        gw.ready_since = time.monotonic()
        gw.last_real_request = gw.ready_since
        assert gw.warmup.maybe_start(gw) is True
        await asyncio.wait_for(gated.started.wait(), 2.0)
        error_task = asyncio.create_task(
            gw.note_backend_error(RuntimeError("boom"), "proxy"))
        await asyncio.wait_for(gated.cancelled_seen.wait(), 2.0)
        await asyncio.sleep(0.05)
        assert not error_task.done(), "pool recycled while warmup task still unwinding"
        assert gated.order == ["cancelled_seen"], gated.order
        assert gw.state == "asleep"
        assert gw.warmup.state == "cancelled"
        assert gw.warmup.last_reason == "sleep"
        gated.release.set()
        await asyncio.wait_for(error_task, 2.0)
        assert gated.order == ["cancelled_seen", "dropped", "aclose_after_drop"], gated.order
        assert old_client.is_closed
        assert gw._client is not old_client
        assert gw.warmup.snapshot()["last_error"] is None
        assert gw.warmup.stats["errors"] == 0
        assert len(gated.requests) == 1
    finally:
        gated.release.set()
        await gw.warmup.close()
        await gw._client.aclose()


async def test_note_backend_error_with_live_backend_cancels_warmup_and_waits(
        tmp_path: pathlib.Path) -> None:
    """If the node still answers, the pool is still dropped: warmup is cancelled first."""
    gw = make_gw(tmp_path, warmup_enabled=True, warmup_model=MODEL_A,
                 warmup_timeout_s=30.0)
    gated = GatedWarmup()
    old_client = TrackingClient(transport=httpx.MockTransport(gated.handler), gated=gated)
    gw._client = old_client

    async def always_healthy() -> bool:
        return True

    gw.healthy = always_healthy  # type: ignore[method-assign]
    try:
        gw.state = "ready"
        gw.ready_since = time.monotonic()
        gw.last_real_request = gw.ready_since
        assert gw.warmup.maybe_start(gw) is True
        await asyncio.wait_for(gated.started.wait(), 2.0)
        error_task = asyncio.create_task(
            gw.note_backend_error(RuntimeError("boom"), "proxy"))
        await asyncio.wait_for(gated.cancelled_seen.wait(), 2.0)
        await asyncio.sleep(0.05)
        assert not error_task.done()
        assert gated.order == ["cancelled_seen"], gated.order
        assert gw.state == "ready"
        assert gw.warmup.state == "cancelled"
        assert gw.warmup.last_reason == "backend_error"
        gated.release.set()
        await asyncio.wait_for(error_task, 2.0)
        assert gated.order == ["cancelled_seen", "dropped", "aclose_after_drop"], gated.order
        assert old_client.is_closed
        assert gw.warmup.snapshot()["last_error"] is None
        assert gw.warmup.stats["errors"] == 0
        assert len(gated.requests) == 1
    finally:
        gated.release.set()
        await gw.warmup.close()
        await gw._client.aclose()


async def test_shutdown_app_waits_for_cancelled_warmup_before_recycling(
        tmp_path: pathlib.Path) -> None:
    """_shutdown_app closes the warmup task before recycling the upstream pool."""
    gw = make_gw(tmp_path, warmup_enabled=True, warmup_model=MODEL_A,
                 warmup_timeout_s=30.0)
    gated = GatedWarmup()
    old_client = TrackingClient(transport=httpx.MockTransport(gated.handler), gated=gated)
    gw._client = old_client
    try:
        gw.state = "ready"
        gw.ready_since = time.monotonic()
        gw.last_real_request = gw.ready_since
        assert gw.warmup.maybe_start(gw) is True
        await asyncio.wait_for(gated.started.wait(), 2.0)
        app = types.SimpleNamespace(state=types.SimpleNamespace())
        shutdown = asyncio.create_task(gateway._shutdown_app(app, gw))
        await asyncio.wait_for(gated.cancelled_seen.wait(), 2.0)
        await asyncio.sleep(0.05)
        assert not shutdown.done(), "shutdown recycled the pool before the warmup ended"
        assert gated.order == ["cancelled_seen"], gated.order
        assert gw.warmup.last_reason == "shutdown"
        gated.release.set()
        await asyncio.wait_for(shutdown, 2.0)
        assert gated.order == ["cancelled_seen", "dropped", "aclose_after_drop"], gated.order
        assert old_client.is_closed
        assert gw.warmup.snapshot()["last_error"] is None
        assert gw.warmup.stats["errors"] == 0
        assert len(gated.requests) == 1
    finally:
        gated.release.set()
        await gw.warmup.close()
        await gw._client.aclose()


async def test_maybe_start_does_not_relaunch_while_cancelled_task_unwinds(
        tmp_path: pathlib.Path) -> None:
    """A warmup cancelled but still unwinding blocks a second launch."""
    gw = make_gw(tmp_path, warmup_enabled=True, warmup_model=MODEL_A,
                 warmup_timeout_s=30.0)
    gated = GatedWarmup()
    gw._client = httpx.AsyncClient(transport=httpx.MockTransport(gated.handler))
    try:
        gw.state = "ready"
        gw.ready_since = time.monotonic()
        gw.last_real_request = gw.ready_since
        assert gw.warmup.maybe_start(gw) is True
        await asyncio.wait_for(gated.started.wait(), 2.0)
        assert gw.warmup.on_request(MODEL_B, "low") is True
        await asyncio.wait_for(gated.cancelled_seen.wait(), 2.0)
        assert gw.warmup.state == "cancelled"
        assert gw.warmup.maybe_start(gw) is False
        assert gw.warmup.stats["starts"] == 1
        assert len(gated.requests) == 1
        gated.release.set()
        await asyncio.wait_for(gw.warmup.close(), 2.0)
        assert gated.dropped.is_set()
        assert gw.warmup._task is None
        assert len(gated.requests) == 1
    finally:
        gated.release.set()
        await gw.warmup.close()
        await gw._client.aclose()


async def test_admin_sleep_endpoint_cancels_inflight_warmup(tmp_path: pathlib.Path) -> None:
    """Finding 2: POST /admin/sleep takes the same sleep path and cancels the warmup."""
    gw = make_gw(tmp_path, warmup_enabled=True, warmup_model=MODEL_A,
                 warmup_timeout_s=30.0, idle_timeout=1.0, min_uptime=0.0,
                 down_timeout=0.1, plug_off_grace=0.1, shutdown_enabled=True)
    rec, started, dropped = slow_recorder()
    gw._client = httpx.AsyncClient(transport=httpx.MockTransport(rec))

    async def never_healthy() -> bool:
        return False

    gw.healthy = never_healthy  # type: ignore[method-assign]
    gw.state = "ready"
    gw.ready_since = time.monotonic() - 3600.0
    gw.last_real_request = gw.ready_since
    app = gateway.build_app(gw)
    try:
        assert gw.warmup.maybe_start(gw) is True
        await asyncio.wait_for(started.wait(), 2.0)
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app),
                                     base_url="http://gateway") as client:
            response = await client.post("/admin/sleep")
        assert response.status_code == 200, response.text
        assert response.json()["warmup"]["state"] == "cancelled"
        assert response.json()["warmup"]["last_reason"] == "sleep"
        assert dropped.is_set()
        assert gw.warmup.stats["errors"] == 0
        assert gw.warmup.snapshot()["last_error"] is None
        assert len(rec.requests) == 1
    finally:
        await gw.warmup.close()
        await gw._client.aclose()


async def test_speech_wake_is_skipped_without_creating_a_task(
        tmp_path: pathlib.Path) -> None:
    """Finding 3: a non-warmable wake records skipped and creates no task."""
    gw = make_gw(tmp_path, warmup_enabled=True, warmup_model=MODEL_A)
    rec = Recorder()
    gw._client = httpx.AsyncClient(transport=httpx.MockTransport(rec))
    try:
        await install_fake_wake(gw)
        gw.state = "asleep"
        assert await gw.ensure_ready(warmup=False) is True
        await asyncio.sleep(0.05)
        snap = gw.warmup.snapshot()
        assert snap["state"] == "skipped"
        assert snap["last_reason"] == "speech_active"
        assert snap["last_error"] is None
        assert snap["stats"] == {"starts": 0, "done": 0, "skipped": 1,
                                 "cancelled": 0, "errors": 0}
        assert gw.warmup._task is None
        assert rec.requests == []
    finally:
        await gw.warmup.close()
        await gw._client.aclose()


def test_speech_realtime_wake_skips_without_warmup_task(tmp_path: pathlib.Path,
                                                        monkeypatch: Any) -> None:
    """Finding 3: the Realtime route itself passes warmup=False to the wake."""
    import pytest
    from fastapi.testclient import TestClient
    from starlette.websockets import WebSocketDisconnect

    cfg = make_cfg(tmp_path, warmup_enabled=True, warmup_model=MODEL_A,
                   speech_url="ws://127.0.0.1:1")
    gw = Gateway(cfg)

    async def fake_wake() -> bool:
        gw.last_wake_at = time.monotonic()
        return True

    async def fake_wait_for_speech(_gw: Any, _url: str, _timeout: float) -> bool:
        return False

    gw._wake_sequence = fake_wake  # type: ignore[method-assign]
    gw.state = "asleep"
    monkeypatch.setattr("speech._wait_for_speech", fake_wait_for_speech)
    app = gateway.build_app(gw)
    with TestClient(app) as client:
        with (pytest.raises(WebSocketDisconnect) as caught,
              client.websocket_connect("/v1/realtime") as ws):
            ws.receive_text()
        assert caught.value.code == 1013
    snap = gw.warmup.snapshot()
    assert snap["state"] == "skipped"
    assert snap["last_reason"] == "speech_active"
    assert snap["stats"]["starts"] == 0
    assert snap["stats"]["cancelled"] == 0
    assert snap["stats"]["errors"] == 0
    assert gw.warmup._task is None
    asyncio.run(gw._client.aclose())


async def test_high_priority_proxy_request_cancels_running_warmup(
        tmp_path: pathlib.Path) -> None:
    """Finding 4(d): a real high-priority HTTP request preempts the warmup."""
    gw = make_gw(tmp_path, warmup_enabled=True, warmup_model=MODEL_A,
                 warmup_timeout_s=30.0)
    warm_started = asyncio.Event()
    warm_dropped = asyncio.Event()
    warm_posts: list[dict[str, Any]] = []
    user_posts: list[dict[str, Any]] = []

    async def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/health":
            return httpx.Response(200, json={"status": "ok"}, request=request)
        body = json.loads(request.content or b"{}")
        if body.get("max_tokens") == 1:
            warm_posts.append(body)
            warm_started.set()
            try:
                await asyncio.sleep(30)
            except asyncio.CancelledError:
                warm_dropped.set()
                raise
            return httpx.Response(200, json=completion(MODEL_A), request=request)
        user_posts.append(body)
        return httpx.Response(200, json=completion(MODEL_A), request=request)

    gw._client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    gw.state = "asleep"
    app = gateway.build_app(gw)
    try:
        assert await gw.ensure_ready() is True
        await asyncio.wait_for(warm_started.wait(), 2.0)
        assert gw.warmup.state == "in_progress"
        started = time.monotonic()
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app),
                                     base_url="http://gateway") as client:
            response = await client.post(
                "/v1/chat/completions",
                json={"model": MODEL_A, "messages": [{"role": "user", "content": "hi"}]},
            )
        elapsed = time.monotonic() - started
        assert response.status_code == 200, response.text
        assert elapsed < 2.0, "the high-priority request is not held behind the warmup"
        assert gw.warmup.state == "cancelled"
        assert gw.warmup.last_reason == "high_priority_request"
        assert [b["model"] for b in user_posts] == [MODEL_A]
        assert len(warm_posts) == 1
        await asyncio.sleep(0.05)
        assert warm_dropped.is_set()
        assert gw.active_models == {}
        assert gw.active_requests == 0
    finally:
        await gw.warmup.close()
        await gw._client.aclose()


async def test_maybe_start_does_not_launch_twice_while_in_progress(
        tmp_path: pathlib.Path) -> None:
    """Finding 4(e): an in-progress warmup is never started a second time."""
    gw = make_gw(tmp_path, warmup_enabled=True, warmup_model=MODEL_A,
                 warmup_timeout_s=30.0)
    rec, started, _dropped = slow_recorder()
    gw._client = httpx.AsyncClient(transport=httpx.MockTransport(rec))
    try:
        gw.state = "ready"
        gw.ready_since = time.monotonic()
        gw.last_real_request = gw.ready_since
        assert gw.warmup.maybe_start(gw) is True
        await asyncio.wait_for(started.wait(), 2.0)
        task = gw.warmup._task
        assert task is not None
        assert gw.warmup.maybe_start(gw) is False
        assert gw.warmup.maybe_start(gw, wake_model=MODEL_B) is False
        assert gw.warmup.state == "in_progress"
        assert gw.warmup.stats["starts"] == 1
        await asyncio.sleep(0.05)
        assert len(rec.requests) == 1
        assert gw.warmup._task is task
    finally:
        await gw.warmup.close()
        await gw._client.aclose()
