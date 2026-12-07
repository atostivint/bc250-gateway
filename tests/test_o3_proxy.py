"""O3: bounded upstream keep-alive pool and SSE keep-alive during TTFT.

Two promises are checked here, both without touching a real socket or a real
power plug:

* the pooled ``httpx.AsyncClient`` keeps a small, expiring keep-alive pool, and
  that pool is dropped explicitly when the node errors or goes to sleep, so a
  swapped-away backend is never reached through a dead socket;
* ``_stream_upstream`` emits ``: bc250-loading`` comments while the first
  upstream byte is late (llama-swap needs 20-60s to swap a model) and relays
  the backend body byte for byte once real data flows.
"""
from __future__ import annotations

import asyncio

import httpx

import gateway
import proxy


class FakeResponse:
    """Stand-in for the httpx.Response handed out by ``client.stream()``."""

    def __init__(self, status_code: int = 200, chunks: tuple[bytes, ...] = (),
                 first_delay: float = 0.0,
                 error: Exception | None = None) -> None:
        self.status_code = status_code
        self._chunks = list(chunks)
        self._first_delay = first_delay
        self._error = error
        self.aread_called = False
        self.closed = False
        self.drained = False

    async def aread(self) -> bytes:
        self.aread_called = True
        return b"upstream said no"

    async def aiter_raw(self):
        try:
            first = True
            while self._chunks:
                chunk = self._chunks.pop(0)
                if first:
                    first = False
                    if self._first_delay:
                        await asyncio.sleep(self._first_delay)
                yield chunk
            if self._error is not None:
                raise self._error
        finally:
            self.drained = True


class FakeStream:
    """Async context manager returned by ``FakeClient.stream()``."""

    def __init__(self, response: FakeResponse, enter_delay: float = 0.0,
                 enter_error: Exception | None = None) -> None:
        self._response = response
        self._enter_delay = enter_delay
        self._enter_error = enter_error
        self.entered = False
        self.exited = False

    async def __aenter__(self) -> FakeResponse:
        if self._enter_delay:
            await asyncio.sleep(self._enter_delay)
        if self._enter_error is not None:
            raise self._enter_error
        self.entered = True
        return self._response

    async def __aexit__(self, exc_type, exc, tb) -> bool:
        self.exited = True
        self._response.closed = True
        return False


class FakeClient:
    """Only the slice of httpx.AsyncClient the relay touches."""

    def __init__(self, stream: FakeStream) -> None:
        self._stream = stream
        self.calls: list[dict] = []
        self.closed = False

    def stream(self, method: str, url: str, **kwargs):
        self.calls.append({"method": method, "url": url, **kwargs})
        return self._stream

    async def aclose(self) -> None:
        self.closed = True


def make_gateway() -> gateway.Gateway:
    gw = gateway.Gateway(gateway.Config())
    gw.state = "ready"
    return gw


def pool_of(client: httpx.AsyncClient) -> dict:
    """The httpcore pool behind the client, as plain attributes."""
    return vars(client._transport._pool)


async def collect(agen) -> list[bytes]:
    return [chunk async for chunk in agen]


def set_tick(interval: float):
    """Shorten the loading cadence for the duration of a test."""
    previous = proxy.LOADING_TICK_S
    proxy.LOADING_TICK_S = interval
    return previous


# --------------------------------------------------------------------------- #
# keep-alive pool
# --------------------------------------------------------------------------- #
def test_upstream_client_keeps_a_bounded_keepalive_pool() -> None:
    gw = make_gateway()
    try:
        pool = pool_of(gw._client)
        assert pool["_max_keepalive_connections"] == gateway.UPSTREAM_KEEPALIVE_CONNECTIONS
        assert 0 < pool["_max_keepalive_connections"] <= 16
        assert pool["_max_connections"] == gateway.UPSTREAM_MAX_CONNECTIONS
        assert pool["_keepalive_expiry"] == gateway.UPSTREAM_KEEPALIVE_EXPIRY_S
        assert 0 < pool["_keepalive_expiry"] <= 60
        # 'connection: close' used to disable the pool outright.
        assert gw._client.headers.get("connection") != "close"
    finally:
        asyncio.run(gw._client.aclose())


async def test_recycle_replaces_the_client_and_closes_the_old_pool() -> None:
    gw = make_gateway()
    old = gw._client
    returned = await gw.recycle_upstream_client("unit test")
    try:
        assert returned is old
        assert gw._client is not old
        assert old.is_closed
        assert not gw._client.is_closed
    finally:
        await gw._client.aclose()


async def test_note_backend_error_recycles_the_pool() -> None:
    gw = make_gateway()
    old = gw._client
    seen: list[str] = []

    async def unreachable() -> bool:
        seen.append("health")
        return False

    gw.healthy = unreachable
    await gw.note_backend_error(httpx.ConnectError("swap in progress"), "stream")
    try:
        assert seen == ["health"]          # PowerMixin still owns the decision
        assert gw.state == "asleep"
        assert gw._client is not old
        assert old.is_closed
    finally:
        await gw._client.aclose()


async def test_sleep_backend_recycles_the_pool() -> None:
    cfg = gateway.Config()
    cfg.down_timeout = 0.05
    cfg.plug_off_grace = 0.0
    gw = gateway.Gateway(cfg)
    gw.state = "ready"

    async def unreachable() -> bool:
        return False

    gw.healthy = unreachable
    old = gw._client
    ok = await gw.sleep_backend()
    try:
        assert ok is True
        assert gw.state == "asleep"
        assert gw._client is not old
        assert old.is_closed
    finally:
        await gw._client.aclose()


# --------------------------------------------------------------------------- #
# SSE keep-alive during the first byte
# --------------------------------------------------------------------------- #
async def test_stream_relays_every_byte_when_the_upstream_is_fast() -> None:
    body = b"data: {\"a\":1}\n\ndata: [DONE]\n\n"

    def handler(request: httpx.Request) -> httpx.Response:
        # stream=, not content=: httpx pre-reads a content= response, and the
        # real backend body is always an unconsumed stream.
        return httpx.Response(200, stream=httpx.ByteStream(body))

    gw = make_gateway()
    gw._client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    try:
        out = await collect(
            proxy._stream_upstream(gw, "POST", "http://backend/v1/chat/completions", {}, b"{}")
        )
        assert b"".join(out) == body
        assert not any(chunk.startswith(b": bc250-loading") for chunk in out)
    finally:
        await gw._client.aclose()


async def test_stream_comments_while_the_response_headers_are_late() -> None:
    response = FakeResponse(chunks=(b"data: hi\n\n",))
    stream = FakeStream(response, enter_delay=0.25)
    gw = make_gateway()
    gw._client = FakeClient(stream)
    previous = set_tick(0.02)
    try:
        out = await collect(
            proxy._stream_upstream(gw, "POST", "http://backend/v1/chat/completions", {}, b"{}")
        )
    finally:
        proxy.LOADING_TICK_S = previous

    comments = [c for c in out if c.startswith(b": bc250-loading")]
    assert len(comments) >= 2, out
    assert all(c.endswith(b"s\n\n") for c in comments)
    assert out[-1] == b"data: hi\n\n"
    assert stream.exited and response.closed


async def test_stream_comments_while_the_first_body_byte_is_late() -> None:
    response = FakeResponse(chunks=(b"data: one\n\n", b"data: two\n\n"), first_delay=0.25)
    stream = FakeStream(response)
    gw = make_gateway()
    gw._client = FakeClient(stream)
    previous = set_tick(0.02)
    try:
        out = await collect(
            proxy._stream_upstream(gw, "POST", "http://backend/v1/chat/completions", {}, b"{}")
        )
    finally:
        proxy.LOADING_TICK_S = previous

    comments = [c for c in out if c.startswith(b": bc250-loading")]
    body = [c for c in out if not c.startswith(b": bc250-loading")]
    assert len(comments) >= 2, out
    # Byte-for-byte relay once data flows: no comment inside the payload.
    assert body == [b"data: one\n\n", b"data: two\n\n"]
    assert stream.exited


async def test_stream_reports_an_upstream_error_status_as_an_event() -> None:
    response = FakeResponse(status_code=503)
    stream = FakeStream(response)
    gw = make_gateway()
    gw._client = FakeClient(stream)
    out = await collect(
        proxy._stream_upstream(gw, "POST", "http://backend/v1/chat/completions", {}, b"{}")
    )
    assert response.aread_called
    assert len(out) == 1 and out[0].startswith(b"event: error\n")
    assert b"503" in out[0] and b"upstream said no" in out[0]
    assert stream.exited


async def test_stream_transport_error_recycles_the_pool_and_ends_with_an_event() -> None:
    response = FakeResponse(chunks=(b"data: half\n\n",), error=httpx.ReadError("gone"))
    stream = FakeStream(response)
    gw = make_gateway()
    fake = FakeClient(stream)
    gw._client = fake

    async def unreachable() -> bool:
        return False

    gw.healthy = unreachable
    out = await collect(
        proxy._stream_upstream(gw, "POST", "http://backend/v1/chat/completions", {}, b"{}")
    )
    try:
        assert stream.exited and response.closed      # released before the recycle
        assert gw._client is not fake
        assert fake.closed                            # the pool that failed is gone
        assert gw.state == "asleep"
        assert out[0] == b"data: half\n\n"
        assert out[-1].startswith(b"event: error\n")
        assert b"backend error" in out[-1]
    finally:
        await gw._client.aclose()


async def test_stream_closes_the_upstream_when_the_client_disconnects() -> None:
    response = FakeResponse(chunks=(b"data: one\n\n", b"data: two\n\n"))
    stream = FakeStream(response)
    gw = make_gateway()
    gw._client = FakeClient(stream)
    agen = proxy._stream_upstream(gw, "POST", "http://backend/v1/chat/completions", {}, b"{}")
    assert await agen.__anext__() == b"data: one\n\n"
    await agen.aclose()
    assert stream.exited and response.closed
