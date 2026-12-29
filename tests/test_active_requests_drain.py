"""#210: every path that moves ``active_requests`` must leave it at zero.

CI polls ``/admin/status`` while draining in-flight work before applying
maintenance. A positive value that outlives the drain timeout is benign only
when a real generation is still running: a leaked +1 would stall the pipeline
forever. These tests pin both sides of that distinction.

* every refusal, early return, upstream failure, client disconnect, Realtime
  close and batch exception releases exactly the slot it reserved;
* a request admitted BEFORE maintenance stays counted until its stream ends,
  so ``active_requests=1`` during the pause is the expected shape, not a bug.
"""

from __future__ import annotations

import asyncio
import pathlib
import sys
import time

import httpx
import pytest
from fastapi.testclient import TestClient
from starlette.responses import StreamingResponse
from starlette.websockets import WebSocketDisconnect

from batch_api import BatchManager

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
import gateway
import proxy
from scheduler import QueueTimeout

MODEL = "high-model"


# --------------------------------------------------------------------------- #
# harness: the slice of httpx.AsyncClient the proxy touches
# --------------------------------------------------------------------------- #
class _FakeResponse:
    def __init__(
        self, status_code: int, chunks: tuple[bytes, ...], error: Exception | None
    ) -> None:
        self.status_code = status_code
        self._chunks = list(chunks)
        self._error = error
        self.closed = False

    async def aread(self) -> bytes:
        return b"upstream said no"

    async def aiter_raw(self):
        try:
            for chunk in self._chunks:
                yield chunk
            if self._error is not None:
                raise self._error
        finally:
            self.closed = True


class _FakeStream:
    def __init__(self, upstream: FakeUpstream) -> None:
        self._upstream = upstream

    async def __aenter__(self) -> _FakeResponse:
        if self._upstream.stream_error is not None:
            raise self._upstream.stream_error
        return _FakeResponse(
            self._upstream.status_code,
            self._upstream.chunks,
            self._upstream.stream_error,
        )

    async def __aexit__(self, exc_type, exc, tb) -> bool:
        return False


class FakeUpstream:
    def __init__(
        self,
        status_code: int = 200,
        chunks: tuple[bytes, ...] = (b'data: {"ok":true}\n\n',),
        error: Exception | None = None,
        stream_error: Exception | None = None,
    ) -> None:
        self.status_code = status_code
        self.chunks = chunks
        self.error = error
        self.stream_error = stream_error
        self.requests: list[str] = []

    async def request(self, method: str, url: str, **kwargs) -> httpx.Response:
        self.requests.append(url)
        if self.error is not None:
            raise self.error
        payload = (
            b'{"ok":true}'
            if self.status_code < 400
            else b'{"error":{"message":"boom"}}'
        )
        return httpx.Response(
            self.status_code, content=payload, request=httpx.Request(method, url)
        )

    def stream(self, method: str, url: str, **kwargs) -> _FakeStream:
        self.requests.append(url)
        return _FakeStream(self)

    async def get(self, url: str, **kwargs) -> httpx.Response:
        return httpx.Response(200, content=b"{}", request=httpx.Request("GET", url))

    async def aclose(self) -> None:
        return None


def _make_app(tmp_path: pathlib.Path, upstream: FakeUpstream, *, state: str = "ready"):
    cfg = gateway.Config(
        models_cache=str(tmp_path / "models.json"),
        keepawake_file=str(tmp_path / "keep-awake"),
    )
    gw = gateway.Gateway(cfg)
    gw._models_cache = {"data": [{"id": MODEL}]}
    gw.state = state
    gw.ready_since = time.monotonic()
    gw._client = upstream  # type: ignore[assignment]
    return gw, gateway.build_app(gw)


def _payload(stream: bool = False, model: str = MODEL) -> dict:
    return {
        "model": model,
        "stream": stream,
        "messages": [{"role": "user", "content": "hi"}],
    }


def _priority(value: str) -> dict[str, str]:
    return {"x-bc250-priority": value}


# --------------------------------------------------------------------------- #
# maintenance gate: before the increment, and no residue after release
# --------------------------------------------------------------------------- #
def test_maintenance_defers_v1_without_touching_the_counter(tmp_path) -> None:
    upstream = FakeUpstream()
    gw, app = _make_app(tmp_path, upstream)
    with TestClient(app) as client:
        gw.maintenance.enable("upgrade", 300)
        chat = client.post(
            "/v1/chat/completions", json=_payload(), headers=_priority("high")
        )
        models = client.get("/v1/models")
        assert chat.status_code == 503, chat.text
        assert models.status_code == 503, models.text
        assert gw.active_requests == 0
        assert upstream.requests == []  # no wake, ticket or upstream call

        gw.maintenance.disable()
        assert client.get("/admin/status").json()["active_requests"] == 0
        assert gw.active_requests == 0


def test_low_maintenance_deferral_counts_as_deferred_not_active(tmp_path) -> None:
    gw, app = _make_app(tmp_path, FakeUpstream())
    with TestClient(app) as client:
        gw.maintenance.enable("upgrade", 300)
        r = client.post(
            "/v1/chat/completions", json=_payload(), headers=_priority("low")
        )
        assert r.status_code == 503, r.text
        assert r.json()["error"]["type"] == "maintenance_deferred"
        assert gw.low_deferred_rejects == 1
        assert gw.active_requests == 0


# --------------------------------------------------------------------------- #
# non-streaming: refusals and upstream errors still run the finally
# --------------------------------------------------------------------------- #
def test_unknown_model_refusal_does_not_increment(tmp_path) -> None:
    upstream = FakeUpstream()
    gw, app = _make_app(tmp_path, upstream)
    with TestClient(app) as client:
        r = client.post("/v1/chat/completions", json=_payload(model="ghost"))
        assert r.status_code == 404, r.text
        assert gw.active_requests == 0
        assert upstream.requests == []


class _TimeoutScheduler:
    """A scheduler whose acquire() always expires: the 429 path after admit."""

    enabled = True

    def snapshot(self) -> dict[str, int]:
        return {
            "slot_limit": 1,
            "low_slots": 1,
            "waiting_high": 0,
            "waiting_low": 1,
            "running_high": 0,
            "running_low": 0,
        }

    async def acquire(self, priority: str, model: str | None = None):
        raise QueueTimeout("park_timeout")

    def note_loaded_model(self, model: str | None) -> None:
        return None


def test_queue_timeout_does_not_increment(tmp_path) -> None:
    gw, app = _make_app(tmp_path, FakeUpstream())
    gw.sched = _TimeoutScheduler()  # type: ignore[assignment]
    with TestClient(app) as client:
        r = client.post(
            "/v1/chat/completions", json=_payload(), headers=_priority("low")
        )
        assert r.status_code == 429, r.text
        assert r.json()["error"]["type"] == "queue_timeout"
        assert gw.active_requests == 0


def test_nonstreaming_success_releases_the_slot(tmp_path) -> None:
    upstream = FakeUpstream(status_code=200)
    gw, app = _make_app(tmp_path, upstream)
    with TestClient(app) as client:
        r = client.post("/v1/chat/completions", json=_payload())
        assert r.status_code == 200, r.text
        assert gw.active_requests == 0


def test_nonstreaming_backend_error_releases_the_slot(tmp_path) -> None:
    upstream = FakeUpstream(error=httpx.ConnectError("refused"))
    gw, app = _make_app(tmp_path, upstream)
    with TestClient(app) as client:
        r = client.post("/v1/chat/completions", json=_payload())
        assert r.status_code == 502, r.text
        assert gw.active_requests == 0


# --------------------------------------------------------------------------- #
# streaming: the slot is held by _tracked until the last chunk / close
# --------------------------------------------------------------------------- #
def test_stream_fully_consumed_releases_the_slot(tmp_path) -> None:
    chunks = (b"data: one\n\n", b"data: two\n\n")
    gw, app = _make_app(tmp_path, FakeUpstream(chunks=chunks))
    with TestClient(app) as client:
        with client.stream(
            "POST", "/v1/chat/completions", json=_payload(stream=True)
        ) as r:
            body = b"".join(r.iter_bytes())
        assert r.status_code == 200
        assert b"data: one" in body and b"data: two" in body
        assert gw.active_requests == 0


class _StalledResponse:
    """Yields one real chunk then hangs: a client cut leaves us mid-stream."""

    status_code = 200

    async def aread(self) -> bytes:
        return b""

    async def aiter_raw(self):
        yield b"data: first\n\n"
        await asyncio.sleep(0.5)  # cut short when the client goes away
        yield b"data: never\n\n"


class _StalledStream:
    def __init__(self) -> None:
        self.response = _StalledResponse()

    async def __aenter__(self) -> _StalledResponse:
        return self.response

    async def __aexit__(self, exc_type, exc, tb) -> bool:
        return False


class _StalledUpstream(FakeUpstream):
    def stream(self, method: str, url: str, **kwargs) -> _StalledStream:
        self.requests.append(url)
        return _StalledStream()


def test_stream_client_disconnect_mid_stream_releases_the_slot(tmp_path) -> None:
    gw, app = _make_app(tmp_path, _StalledUpstream())
    with TestClient(app) as client:
        with client.stream(
            "POST", "/v1/chat/completions", json=_payload(stream=True)
        ) as r:
            assert b"data: first" in next(r.iter_bytes())
        # StreamingResponse's body generator is closed on response teardown;
        # its finally is what decrements here (the handler already returned).
        assert gw.active_requests == 0


async def test_asgi_early_disconnect_releases_the_slot(tmp_path) -> None:
    # Starlette races stream_response() against listen_for_disconnect(). Even
    # when the socket is already gone, the body generator is started and its
    # finally must release the slot - never leave the +1 behind.
    gw, _app = _make_app(tmp_path, FakeUpstream())

    async def source():
        yield b"never sent"

    gw.active_requests = 1
    response = StreamingResponse(
        proxy._tracked(gw, source()), media_type="text/event-stream"
    )
    scope = {
        "type": "http",
        "asgi": {"version": "3.0"},
        "http_version": "1.1",
        "method": "POST",
        "scheme": "http",
        "path": "/",
        "raw_path": b"/",
        "query_string": b"",
        "root_path": "",
        "headers": [],
        "client": ("127.0.0.1", 1),
        "server": ("test", 80),
    }

    async def receive():
        return {"type": "http.disconnect"}

    async def send(message):
        return None

    await response(scope, receive, send)
    assert gw.active_requests == 0


async def test_tracked_generator_releases_when_cut_before_first_chunk(tmp_path) -> None:
    # Same contract as a client cut while only ': bc250-loading' comments have
    # left: the generator has started, is waiting on the backend, and its
    # finally must still release the slot reserved by proxy().
    gw, _app = _make_app(tmp_path, FakeUpstream())
    release = asyncio.Event()

    async def source():
        await release.wait()  # no chunk has been yielded yet
        yield b"late"

    gw.active_requests = 1
    tracked = proxy._tracked(gw, source())
    pending = asyncio.create_task(tracked.__anext__())
    await asyncio.sleep(0)  # let the generator enter its try/finally
    assert gw.active_requests == 1

    pending.cancel()
    with pytest.raises(asyncio.CancelledError):
        await pending
    await tracked.aclose()
    assert gw.active_requests == 0
    release.set()


def test_stream_upstream_error_releases_the_slot(tmp_path) -> None:
    upstream = FakeUpstream(stream_error=httpx.ConnectError("refused"))
    gw, app = _make_app(tmp_path, upstream)
    with TestClient(app) as client:
        with client.stream(
            "POST", "/v1/chat/completions", json=_payload(stream=True)
        ) as r:
            body = r.read()
        assert b"backend error" in body
        assert gw.active_requests == 0


async def test_tracked_generator_releases_on_early_close(tmp_path) -> None:
    gw, _app = _make_app(tmp_path, FakeUpstream())

    async def source():
        yield b"a"
        yield b"b"

    gw.active_requests = 1  # what proxy() does before handing off the stream
    tracked = proxy._tracked(gw, source())
    assert await tracked.__anext__() == b"a"
    await tracked.aclose()
    assert gw.active_requests == 0


async def test_tracked_generator_releases_on_exception(tmp_path) -> None:
    gw, _app = _make_app(tmp_path, FakeUpstream())

    async def source():
        yield b"a"
        raise RuntimeError("upstream exploded")

    gw.active_requests = 1
    tracked = proxy._tracked(gw, source())
    assert await tracked.__anext__() == b"a"
    with pytest.raises(RuntimeError, match="upstream exploded"):
        await tracked.__anext__()
    assert gw.active_requests == 0


# --------------------------------------------------------------------------- #
# Realtime: auth / maintenance refusals are before the increment, 1013 after
# --------------------------------------------------------------------------- #
def test_realtime_auth_refusal_does_not_increment(tmp_path) -> None:
    cfg = gateway.Config(
        models_cache=str(tmp_path / "models.json"),
        keepawake_file=str(tmp_path / "keep-awake"),
    )
    cfg.clients = [gateway.Client(name="named", key="secret", priority="high")]
    gw = gateway.Gateway(cfg)
    gw.state = "ready"
    with TestClient(gateway.build_app(gw)) as client:
        with (
            pytest.raises(WebSocketDisconnect) as caught,
            client.websocket_connect("/v1/realtime") as ws,
        ):
            ws.receive_text()
        assert caught.value.code == 1008
        assert gw.active_requests == 0


def test_realtime_maintenance_1013_does_not_increment(tmp_path) -> None:
    gw, app = _make_app(tmp_path, FakeUpstream())
    with TestClient(app) as client:
        gw.maintenance.enable("upgrade", 300)
        for path in ("/v1/realtime", "/v1/realtime-lfm3"):
            with (
                pytest.raises(WebSocketDisconnect) as caught,
                client.websocket_connect(path) as ws,
            ):
                ws.receive_text()
            assert caught.value.code == 1013, (path, caught.value.code)
            assert "maintenance" in caught.value.reason
        assert gw.active_requests == 0
        assert gw.wakes == 0


def test_realtime_cold_start_failure_1013_releases_the_slot(tmp_path) -> None:
    gw, app = _make_app(tmp_path, FakeUpstream(), state="asleep")
    # A configured speech backend is what lets the handler reach the cold
    # start check; without one it closes with 1012 before reserving a slot.
    gw.cfg.speech_url = "ws://127.0.0.1:1"

    async def no_wake(*_args: object, **_kwargs: object) -> bool:
        return False

    gw.ensure_ready = no_wake  # type: ignore[assignment]
    with TestClient(app) as client:
        with (
            pytest.raises(WebSocketDisconnect) as caught,
            client.websocket_connect("/v1/realtime") as ws,
        ):
            ws.receive_text()
        assert caught.value.code == 1013
        assert gw.active_requests == 0


def test_lfm3_cold_start_failure_1013_releases_the_slot(tmp_path) -> None:
    gw, app = _make_app(tmp_path, FakeUpstream(), state="asleep")
    gw.cfg.lfm3_realtime_url = "ws://127.0.0.1:1"
    gw.cfg.lfm3_realtime_model = MODEL

    async def no_wake(*_args: object, **_kwargs: object) -> bool:
        return False

    gw.ensure_ready = no_wake  # type: ignore[assignment]
    with TestClient(app) as client:
        with (
            pytest.raises(WebSocketDisconnect) as caught,
            client.websocket_connect("/v1/realtime-lfm3") as ws,
        ):
            ws.receive_text()
        assert caught.value.code == 1013
        assert gw.active_requests == 0


# --------------------------------------------------------------------------- #
# batch worker: _enter_active() is paired in a finally, even on exceptions
# --------------------------------------------------------------------------- #
class _BatchClient:
    def __init__(self) -> None:
        self.calls: list[str] = []

    async def post(self, url: str, headers: dict, content: bytes, timeout: object):
        self.calls.append(url)
        raise RuntimeError("upstream exploded")


class _WorkerGateway:
    def __init__(self, ready: bool = True) -> None:
        self.active_requests = 0
        self.state = "ready"
        self.ready_since = 0.0
        self.active_speech_sessions = 0
        self.speech_running = False
        self.last_low_request = 0.0
        self.low_deferred_rejects = 0
        self._client = _BatchClient()
        self.ready = ready
        self.errors: list[tuple[str, str]] = []

    async def ensure_ready(self, model: str | None = None) -> bool:
        return self.ready

    def note_request(self, priority: str) -> None:
        return None

    async def note_backend_error(self, exc: Exception, where: str) -> None:
        self.errors.append((where, str(exc)))

    async def stop_speech_if_running(self, reason: str) -> bool:
        return False


class _WorkerCfg:
    def __init__(self) -> None:
        self.backend_url = "http://backend.invalid:8080"
        self.speech_stop_for_models: set[str] = set()


def _manager(tmp_path: pathlib.Path, gw: _WorkerGateway) -> BatchManager:
    return BatchManager(
        tmp_path / "batch",
        gw,
        _WorkerCfg(),
        lambda request: object(),
        lambda config, path, body: False,
    )


def _item() -> dict:
    return {
        "custom_id": "one",
        "url": "/v1/chat/completions",
        "body": {"model": MODEL, "messages": []},
    }


def test_batch_worker_releases_slot_on_upstream_exception(tmp_path) -> None:
    gw = _WorkerGateway()
    manager = _manager(tmp_path, gw)
    row = asyncio.run(manager._replay_item(_item(), admitted=True))
    # The exception must come from the upstream call, not from a missing
    # cfg.backend_url in the fake: assert the URL reached, the exact message
    # recorded by note_backend_error, and the message in the replay row.
    assert gw._client.calls == ["http://backend.invalid:8080/v1/chat/completions"]
    assert gw.errors == [("batch", "upstream exploded")]
    assert row["response"]["status_code"] == 502
    assert "upstream exploded" in row["response"]["body"]["error"]["message"]
    assert gw.active_requests == 0


def test_batch_worker_does_not_increment_when_not_admitted(tmp_path) -> None:
    gw = _WorkerGateway()
    row = asyncio.run(_manager(tmp_path, gw)._replay_item(_item(), admitted=False))
    assert row["response"]["status_code"] == 500
    assert gw.active_requests == 0


def test_batch_worker_does_not_increment_on_wake_failure(tmp_path) -> None:
    gw = _WorkerGateway(ready=False)
    row = asyncio.run(_manager(tmp_path, gw)._replay_item(_item(), admitted=True))
    assert row["response"]["status_code"] == 500
    assert gw.active_requests == 0


# --------------------------------------------------------------------------- #
# the observed CI shape: a long request admitted before the maintenance pause
# --------------------------------------------------------------------------- #
async def test_inflight_stream_outlives_maintenance_and_drains_to_zero(
    tmp_path,
) -> None:
    entered = asyncio.Event()
    release = asyncio.Event()

    class _SlowResponse:
        status_code = 200

        async def aread(self) -> bytes:
            return b""

        async def aiter_raw(self):
            entered.set()
            await release.wait()  # 100-250s Hindsight generation, compressed
            yield b'data: {"ok":true}\n\n'

    class _SlowStream:
        async def __aenter__(self) -> _SlowResponse:
            return _SlowResponse()

        async def __aexit__(self, exc_type, exc, tb) -> bool:
            return False

    class _SlowUpstream(FakeUpstream):
        def stream(self, method: str, url: str, **kwargs) -> _SlowStream:
            self.requests.append(url)
            return _SlowStream()

    gw, app = _make_app(tmp_path, _SlowUpstream())
    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(
        transport=transport, base_url="http://testserver"
    ) as client:
        task = asyncio.create_task(
            client.post("/v1/chat/completions", json=_payload(stream=True))
        )
        await asyncio.wait_for(entered.wait(), timeout=5)
        assert gw.active_requests == 1

        gw.maintenance.enable("upgrade", 300)
        status = (await client.get("/admin/status")).json()
        assert status["maintenance"]["enabled"] is True
        assert status["active_requests"] == 1  # what CI sees - not a leak

        refused = await client.post(
            "/v1/chat/completions", json=_payload(), headers=_priority("low")
        )
        assert refused.status_code == 503
        assert gw.active_requests == 1  # deferred work adds no slot

        release.set()
        answer = await asyncio.wait_for(task, timeout=5)
        assert answer.status_code == 200
        assert gw.active_requests == 0  # drained once the generation ended
        assert (await client.get("/admin/status")).json()["active_requests"] == 0
