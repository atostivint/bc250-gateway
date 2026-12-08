"""D5: an upstream 5xx or a transport failure must not reset the idle clock.

``last_real_request`` — and therefore ``idle_for_s`` in /admin/status and
/metrics — may only advance when the upstream actually served the request,
i.e. a response was received with status < 500. A 4xx counts as real (the
backend did process the request); an upstream 5xx, an ``httpx.RequestError``
before any generation (the 502 path) and every pre-upstream refusal (unknown
model 404, no-wake 503, low-deferred 503, queue timeout 429, wake failure
503) do not.

Design notes (documented choice):

* admission in the proxy endpoint is accounted with ``real=False``: only the
  upstream outcome decides, so the pre-upstream refusals listed above are
  excluded from the idle clock;
* ``note_backend_error()`` still resets the clock when its /health probe
  answers 200 — that probe is itself a served upstream response, and
  tests/test_state_drift.py + tests/test_priority.py pin that behaviour, so it
  is deliberately left alone. In these tests the probe fails too (the node is
  really down), so the 502 path leaves the clock untouched end to end.
"""
from __future__ import annotations

import pathlib
import sys
import time

import httpx
from fastapi.testclient import TestClient

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))

import gateway  # noqa: E402

MODEL = "test-model"
OLD = 3600.0  # the clock is set one hour in the past before each request


# --------------------------------------------------------------------------- #
# fake upstream: only the slice of httpx.AsyncClient the proxy touches
# (same shape as tests/test_o10_wiring.py)
# --------------------------------------------------------------------------- #
class FakeResponse:
    def __init__(self, status_code: int, chunks: tuple[bytes, ...]) -> None:
        self.status_code = status_code
        self._chunks = list(chunks)

    async def aread(self) -> bytes:
        return b"upstream said no"

    async def aiter_raw(self):
        while self._chunks:
            yield self._chunks.pop(0)


class FakeStream:
    def __init__(self, upstream: "FakeUpstream") -> None:
        self._upstream = upstream

    async def __aenter__(self) -> FakeResponse:
        if self._upstream.error is not None:
            raise self._upstream.error
        return FakeResponse(self._upstream.status_code, self._upstream.chunks)

    async def __aexit__(self, exc_type, exc, tb) -> bool:
        return False


class FakeUpstream:
    def __init__(self, status_code: int = 200,
                 chunks: tuple[bytes, ...] = (b'data: {"ok":true}\n\n',),
                 error: Exception | None = None) -> None:
        self.status_code = status_code
        self.chunks = chunks
        self.error = error

    async def request(self, method: str, url: str, **kwargs: object) -> httpx.Response:
        if self.error is not None:
            raise self.error
        body = b'{"ok":true}' if self.status_code < 400 else b'{"error":{"message":"boom"}}'
        return httpx.Response(self.status_code, content=body,
                              request=httpx.Request(method, url))

    def stream(self, method: str, url: str, **kwargs: object) -> FakeStream:
        return FakeStream(self)

    async def get(self, url: str, **kwargs: object) -> httpx.Response:
        """Health probe used by note_backend_error: the node is down too."""
        if self.error is not None:
            raise self.error
        return httpx.Response(200, content=b"{}", request=httpx.Request("GET", url))

    async def aclose(self) -> None:
        pass


def _make_gw(tmp_path: pathlib.Path, upstream: FakeUpstream) -> gateway.Gateway:
    cfg = gateway.Config(
        models_cache=str(tmp_path / "models.json"),
        keepawake_file=str(tmp_path / "keep-awake"),
    )
    gw = gateway.Gateway(cfg)
    gw._models_cache = {"data": [{"id": MODEL}]}
    gw.state = "ready"
    old = time.monotonic() - OLD
    gw.ready_since = old
    gw.last_real_request = old
    gw._client = upstream  # type: ignore[assignment]
    return gw


def _payload(stream: bool = False) -> dict:
    return {"model": MODEL, "stream": stream,
            "messages": [{"role": "user", "content": "hi"}]}


def _idle_s(gw: gateway.Gateway) -> float:
    return time.monotonic() - gw.last_real_request


def _status_idle_s(client: TestClient) -> float:
    r = client.get("/admin/status")
    assert r.status_code == 200, r.text
    return float(r.json()["idle_for_s"])


# --------------------------------------------------------------------------- #
# non-streaming, through the real app
# --------------------------------------------------------------------------- #
def test_upstream_500_does_not_reset_idle_clock(tmp_path) -> None:
    gw = _make_gw(tmp_path, FakeUpstream(status_code=500))
    with TestClient(gateway.build_app(gw)) as client:
        r = client.post("/v1/chat/completions", json=_payload())
        assert r.status_code == 500, r.text
        assert _idle_s(gw) > OLD - 60, f"idle {_idle_s(gw):.1f}s"
        assert _status_idle_s(client) > OLD - 60


def test_transport_error_502_does_not_reset_idle_clock(tmp_path) -> None:
    gw = _make_gw(tmp_path, FakeUpstream(error=httpx.ConnectError("refused")))
    with TestClient(gateway.build_app(gw)) as client:
        r = client.post("/v1/chat/completions", json=_payload())
        assert r.status_code == 502, r.text
        # The health probe fails too, so the node is marked asleep and
        # /admin/status reports idle_for_s = None; the clock itself must not
        # have moved.
        assert gw.state == "asleep", gw.state
        assert _idle_s(gw) > OLD - 60, f"idle {_idle_s(gw):.1f}s"


def test_upstream_200_resets_idle_clock(tmp_path) -> None:
    gw = _make_gw(tmp_path, FakeUpstream(status_code=200))
    with TestClient(gateway.build_app(gw)) as client:
        r = client.post("/v1/chat/completions", json=_payload())
        assert r.status_code == 200, r.text
        assert _idle_s(gw) < 5.0, f"idle {_idle_s(gw):.1f}s"
        assert _status_idle_s(client) < 5.0


def test_upstream_400_counts_as_real_and_resets_idle_clock(tmp_path) -> None:
    gw = _make_gw(tmp_path, FakeUpstream(status_code=400))
    with TestClient(gateway.build_app(gw)) as client:
        r = client.post("/v1/chat/completions", json=_payload())
        assert r.status_code == 400, r.text
        assert _idle_s(gw) < 5.0, f"idle {_idle_s(gw):.1f}s"
        assert _status_idle_s(client) < 5.0


# --------------------------------------------------------------------------- #
# streaming: the `served` cell decides, the SSE error event must not
# --------------------------------------------------------------------------- #
def test_stream_upstream_500_does_not_reset_idle_clock(tmp_path) -> None:
    gw = _make_gw(tmp_path, FakeUpstream(status_code=500))
    with TestClient(gateway.build_app(gw)) as client:
        with client.stream("POST", "/v1/chat/completions",
                           json=_payload(stream=True)) as r:
            body = r.read()
        assert r.status_code == 200, r.status_code  # the SSE envelope is 200
        assert b"error" in body, body[:200]
        assert _idle_s(gw) > OLD - 60, f"idle {_idle_s(gw):.1f}s"
        assert _status_idle_s(client) > OLD - 60


def test_stream_transport_error_does_not_reset_idle_clock(tmp_path) -> None:
    gw = _make_gw(tmp_path, FakeUpstream(error=httpx.ConnectError("refused")))
    with TestClient(gateway.build_app(gw)) as client:
        with client.stream("POST", "/v1/chat/completions",
                           json=_payload(stream=True)) as r:
            body = r.read()
        assert b"backend error" in body, body[:200]
        assert _idle_s(gw) > OLD - 60, f"idle {_idle_s(gw):.1f}s"


def test_stream_upstream_200_resets_idle_clock(tmp_path) -> None:
    gw = _make_gw(tmp_path, FakeUpstream(status_code=200))
    with TestClient(gateway.build_app(gw)) as client:
        with client.stream("POST", "/v1/chat/completions",
                           json=_payload(stream=True)) as r:
            body = r.read()
        assert b'data: {"ok":true}' in body, body[:200]
        assert _idle_s(gw) < 5.0, f"idle {_idle_s(gw):.1f}s"
        assert _status_idle_s(client) < 5.0


def test_stream_upstream_400_counts_as_real(tmp_path) -> None:
    gw = _make_gw(tmp_path, FakeUpstream(status_code=400))
    with TestClient(gateway.build_app(gw)) as client:
        with client.stream("POST", "/v1/chat/completions",
                           json=_payload(stream=True)) as r:
            body = r.read()
        assert b"error" in body, body[:200]
        assert _idle_s(gw) < 5.0, f"idle {_idle_s(gw):.1f}s"
