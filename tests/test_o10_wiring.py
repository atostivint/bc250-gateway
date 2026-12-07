"""O10: the O1 registry is actually fed, and the batch store drained on exit.

O1 shipped ``telemetry.py`` with a registry nobody wrote to, and O6 shipped
``BatchStoreMixin.flush_store()`` with nobody calling it. These tests pin the
wiring: one proxied request must move the latency, request and error series,
the queue and the waker must move theirs, a replayed batch item must be counted,
and the FastAPI shutdown event must drain the store — without ever crashing.
"""
from __future__ import annotations

import asyncio
import contextlib
import pathlib
import sys
import tempfile
from typing import ClassVar

import httpx
import pytest

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
import gateway
import proxy
import scheduler
import telemetry
from batch_api import BatchManager


# --------------------------------------------------------------------------- #
# harness
# --------------------------------------------------------------------------- #
@contextlib.contextmanager
def fresh():
    """Empty registry for the duration of a test."""
    telemetry.reset()
    try:
        yield telemetry
    finally:
        telemetry.reset()


class FakeUpstream:
    """Only the slice of ``httpx.AsyncClient`` the proxy touches."""

    def __init__(self, status_code: int = 200, payload: bytes = b'{"ok":true}',
                 chunks: tuple[bytes, ...] = (b"data: hi\n\n",),
                 error: Exception | None = None) -> None:
        self.status_code = status_code
        self.payload = payload
        self.chunks = list(chunks)
        self.error = error
        self.requests: list[str] = []
        self.closed = False

    async def request(self, method: str, url: str, **kwargs: object) -> httpx.Response:
        self.requests.append(url)
        if self.error is not None:
            raise self.error
        return httpx.Response(self.status_code, content=self.payload,
                              request=httpx.Request(method, url))

    def stream(self, method: str, url: str, **kwargs: object) -> FakeStream:
        self.requests.append(url)
        return FakeStream(self)

    async def get(self, url: str, **kwargs: object) -> httpx.Response:
        """Health probe used by note_backend_error: the node answers again."""
        return httpx.Response(200, content=b"{}", request=httpx.Request("GET", url))

    async def aclose(self) -> None:
        self.closed = True


class FakeStream:
    """Async context manager returned by ``FakeUpstream.stream()``."""

    def __init__(self, upstream: FakeUpstream) -> None:
        self._upstream = upstream

    async def __aenter__(self) -> FakeResponse:
        if self._upstream.error is not None:
            raise self._upstream.error
        return FakeResponse(self._upstream)

    async def __aexit__(self, exc_type, exc, tb) -> bool:
        return False


class FakeResponse:
    status_code = 200

    def __init__(self, upstream: FakeUpstream) -> None:
        self.status_code = upstream.status_code
        self._chunks = list(upstream.chunks)

    async def aread(self) -> bytes:
        return b"upstream said no"

    async def aiter_raw(self):
        while self._chunks:
            yield self._chunks.pop(0)


def make_gateway(tmp: pathlib.Path, upstream: FakeUpstream) -> gateway.Gateway:
    cfg = gateway.Config(
        models_cache=str(tmp / "models.json"),
        keepawake_file=str(tmp / "keep-awake"),
    )
    gw = gateway.Gateway(cfg)
    gw._models_cache = {"data": [{"id": "high-model"}, {"id": "low-model"}]}
    gw.state = "ready"
    gw._client = upstream
    return gw


async def collect(agen) -> list[bytes]:
    return [chunk async for chunk in agen]


# --------------------------------------------------------------------------- #
# proxy: TTFT, upstream duration, per-model requests, backend errors
# --------------------------------------------------------------------------- #
def test_stream_relay_feeds_ttft_duration_and_the_request_counter() -> None:
    with fresh():
        async def scenario() -> None:
            with tempfile.TemporaryDirectory() as tmp:
                upstream = FakeUpstream()
                gw = make_gateway(pathlib.Path(tmp), upstream)
                chunks = await collect(proxy._stream_upstream(
                    gw, "POST", "http://backend/v1/chat/completions", {}, b"{}",
                    model="high-model", priority="low"))
                assert chunks == [b"data: hi\n\n"]

        asyncio.run(scenario())

        # One first byte, one exchange, one admitted request.
        assert telemetry.histogram_count(
            "ttft_seconds", model="high-model", priority="low") == 1
        assert telemetry.histogram_count(
            "upstream_duration_seconds", model="high-model", status_class="2xx") == 1
        assert telemetry.counter(
            "requests_by_model_total", model="high-model", priority="low",
            status_class="2xx") == 1


def test_stream_relay_counts_a_backend_error_by_call_site() -> None:
    with fresh():
        async def scenario() -> list[bytes]:
            with tempfile.TemporaryDirectory() as tmp:
                upstream = FakeUpstream(error=httpx.ConnectError("node asleep"))
                gw = make_gateway(pathlib.Path(tmp), upstream)
                try:
                    return await collect(proxy._stream_upstream(
                        gw, "POST", "http://backend/v1/chat/completions", {}, b"{}",
                        model="high-model"))
                finally:
                    await gw._client.aclose()

        chunks = asyncio.run(scenario())

        assert telemetry.counter("backend_errors_total", where="stream") == 1
        assert telemetry.histogram_count(
            "upstream_duration_seconds", model="high-model",
            status_class="unknown") == 1
        assert any(b"backend error" in chunk for chunk in chunks)


def test_proxied_request_feeds_the_series_through_metrics() -> None:
    """The end-to-end path: one POST, then the series show up in /metrics."""
    from fastapi.testclient import TestClient

    with fresh():
        with tempfile.TemporaryDirectory() as tmp:
            upstream = FakeUpstream()
            gw = make_gateway(pathlib.Path(tmp), upstream)
            app = gateway.build_app(gw)
            with TestClient(app) as client:
                answer = client.post("/v1/chat/completions",
                                     json={"model": "high-model", "messages": []})
                assert answer.status_code == 200
                body = client.get("/metrics").text

        assert telemetry.counter(
            "requests_by_model_total", model="high-model", priority="high",
            status_class="2xx") == 1
        assert "bc250_gateway_requests_by_model_total" in body
        assert 'status_class="2xx"' in body


def test_proxied_request_counts_the_upstream_failure_by_call_site() -> None:
    from fastapi.testclient import TestClient

    with fresh():
        with tempfile.TemporaryDirectory() as tmp:
            upstream = FakeUpstream(error=httpx.ConnectError("node asleep"))
            gw = make_gateway(pathlib.Path(tmp), upstream)
            app = gateway.build_app(gw)
            with TestClient(app) as client:
                answer = client.post("/v1/chat/completions",
                                     json={"model": "high-model", "messages": []})
                assert answer.status_code == 502
            asyncio.run(gw._client.aclose())

        assert telemetry.counter("backend_errors_total", where="proxy") == 1
        assert telemetry.counter(
            "requests_by_model_total", model="high-model", priority="high",
            status_class="unknown") == 1


# --------------------------------------------------------------------------- #
# scheduler: queue wait, queue timeout, model switch
# --------------------------------------------------------------------------- #
def test_queue_wait_is_recorded_at_admission() -> None:
    with fresh():
        sched = scheduler.Scheduler(1, 1, 0.0)
        ticket = asyncio.run(sched.acquire("high", model="high-model"))
        try:
            assert telemetry.histogram_count(
                "queue_wait_seconds", priority="high") == 1
        finally:
            ticket.release()


def test_a_park_timeout_is_counted_by_priority() -> None:
    with fresh():
        async def scenario() -> None:
            sched = scheduler.Scheduler(1, 1, 0.05)
            held = await sched.acquire("high", model="high-model")
            try:
                with pytest.raises(scheduler.QueueTimeout):
                    await sched.acquire("low", model="low-model")
            finally:
                held.release()

        asyncio.run(scenario())
        assert telemetry.counter("queue_timeouts_total", priority="low") == 1


def test_a_model_change_on_the_backend_is_counted_once() -> None:
    with fresh():
        sched = scheduler.Scheduler(1, 1, 0.0)
        sched.note_loaded_model("high-model")
        sched.note_loaded_model("high-model")      # same model: no switch
        sched.note_loaded_model("low-model")       # the backend swapped
        assert telemetry.counter(
            "model_switches_total", model="high-model", cause="request") == 1
        assert telemetry.counter(
            "model_switches_total", model="low-model", cause="request") == 1


# --------------------------------------------------------------------------- #
# power: wake duration, success and failure
# --------------------------------------------------------------------------- #
def test_a_successful_wake_records_its_duration() -> None:
    with fresh():
        async def scenario() -> bool:
            with tempfile.TemporaryDirectory() as tmp:
                gw = make_gateway(pathlib.Path(tmp), FakeUpstream())
                gw.state = "asleep"      # force a wake

                async def healthy() -> bool:
                    return True

                gw.healthy = healthy
                try:
                    return await gw.ensure_ready()
                finally:
                    await gw._client.aclose()

        assert asyncio.run(scenario()) is True
        assert telemetry.histogram_count("wake_duration_seconds", kind="cold") == 1


def test_a_failed_wake_is_recorded_too() -> None:
    with fresh():
        async def scenario() -> bool:
            with tempfile.TemporaryDirectory() as tmp:
                gw = make_gateway(pathlib.Path(tmp), FakeUpstream())
                gw.state = "asleep"

                async def healthy() -> bool:
                    return False

                gw.healthy = healthy
                cfg = gw.cfg
                previous = cfg.wake_command
                cfg.wake_command = ""            # _power_on raises PowerError
                try:
                    return await gw.ensure_ready()
                finally:
                    cfg.wake_command = previous
                    await gw._client.aclose()

        assert asyncio.run(scenario()) is False
        assert telemetry.histogram_count("wake_duration_seconds", kind="cold") == 1


# --------------------------------------------------------------------------- #
# batch: one series per replayed item
# --------------------------------------------------------------------------- #
class _BatchGateway:
    """Only what ``_replay_item`` reads."""

    active_requests = 0
    last_low_request = 0.0
    speech_running = False
    active_speech_sessions = 0

    def __init__(self) -> None:
        self.low_notes = 0

    def note_request(self, priority: str) -> None:
        self.low_notes += 1

    async def note_backend_error(self, exc: Exception, where: str) -> None:
        raise AssertionError(f"unexpected backend error: {exc}")


class _BatchCfg:
    backend_url = "http://backend:8080"
    batch_adapter_wait_s = 0.01
    batch_adapter_max_group = 8
    batch_adapter_result_timeout_s = 30.0
    speech_stop_for_models: ClassVar[set[str]] = set()


def test_a_replayed_batch_item_is_counted_by_model_and_outcome(tmp_path) -> None:
    with fresh():
        manager = BatchManager(tmp_path / "batch", _BatchGateway(), _BatchCfg(),
                               lambda request: object(),
                               lambda config, path, body: False)
        item = {"custom_id": "c1", "body": {"model": "high-model", "messages": []}}
        # Not admitted: the item still ended, on a 500, and is counted as failed.
        asyncio.run(manager._replay_item(item, admitted=False))
        assert telemetry.counter(
            "batch_requests_total", model="high-model", status="failed") == 1


# --------------------------------------------------------------------------- #
# gateway shutdown: the last batch snapshot reaches the disk
# --------------------------------------------------------------------------- #
class StubManager:
    """Minimal BatchManager stand-in for the shutdown path."""

    def __init__(self, error: Exception | None = None) -> None:
        self.calls = 0
        self.error = error

    async def flush_store(self) -> None:
        self.calls += 1
        if self.error is not None:
            raise self.error


def _app_with_manager(manager: StubManager | None):
    with tempfile.TemporaryDirectory() as tmp:
        gw = make_gateway(pathlib.Path(tmp), FakeUpstream())
        app = gateway.build_app(gw)
        if manager is not None:
            app.state.batch_manager = manager
        return app, gw


def test_shutdown_flushes_the_batch_store() -> None:
    manager = StubManager()
    app, gw = _app_with_manager(manager)
    try:
        asyncio.run(gateway._shutdown_app(app, gw))
    finally:
        asyncio.run(gw._client.aclose())
    assert manager.calls == 1


def test_shutdown_survives_a_failing_flush() -> None:
    manager = StubManager(error=RuntimeError("disk gone"))
    app, gw = _app_with_manager(manager)
    try:
        asyncio.run(gateway._shutdown_app(app, gw))     # must not raise
    finally:
        asyncio.run(gw._client.aclose())
    assert manager.calls == 1


def test_shutdown_without_a_batch_manager_does_not_crash() -> None:
    app, gw = _app_with_manager(None)
    assert getattr(app.state, "batch_manager", None) is None
    try:
        asyncio.run(gateway._shutdown_app(app, gw))
    finally:
        asyncio.run(gw._client.aclose())


def test_the_shutdown_event_drains_the_store() -> None:
    """A real FastAPI shutdown event must reach the flush, not a bare call."""
    from fastapi.testclient import TestClient

    manager = StubManager()
    app, gw = _app_with_manager(manager)

    async def _handler() -> None:
        await gateway.flush_batch_store(app)

    app.add_event_handler("shutdown", _handler)
    try:
        with TestClient(app):
            assert manager.calls == 0            # nothing drained while serving
    finally:
        asyncio.run(gw._client.aclose())
    assert manager.calls == 1
