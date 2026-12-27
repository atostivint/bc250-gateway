"""O11: who calls the gateway, on /metrics, in the logs and in /admin/status.

One request has to answer three questions for three consumers: Grafana (a
bounded ``bc250_gateway_requests_by_client_total`` plus a
``bc250_gateway_last_request_timestamp_seconds`` gauge it can ``topk(5, ...)``),
Loki (exactly one structured INFO line per request) and Home Assistant (the
``rest:`` sensor reading ``/admin/status``). The tests pin the resolution order,
the cardinality cap, the exactly-once accounting, and the fact that the
pre-existing series are left alone.
"""
from __future__ import annotations

import contextlib
import logging
import pathlib
import sys
import tempfile
import time
from typing import Any

import httpx
import pytest
from fastapi.testclient import TestClient
from starlette.websockets import WebSocketDisconnect

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
import gateway
import telemetry


# --------------------------------------------------------------------------- #
# harness
# --------------------------------------------------------------------------- #
@contextlib.contextmanager
def fresh():
    """Empty registry and empty caller log for the duration of a test."""
    telemetry.reset()
    try:
        yield telemetry
    finally:
        telemetry.reset()


class FakeUpstream:
    """Only the slice of ``httpx.AsyncClient`` the proxy touches."""

    def __init__(self, status_code: int = 200, payload: bytes = b'{"ok":true}',
                 chunks: tuple[bytes, ...] = (b"data: hi\n\n",)) -> None:
        self.status_code = status_code
        self.payload = payload
        self.chunks = list(chunks)
        self.requests: list[str] = []

    async def request(self, method: str, url: str, **kwargs: Any) -> httpx.Response:
        self.requests.append(url)
        return httpx.Response(self.status_code, content=self.payload,
                              request=httpx.Request(method, url))

    def stream(self, method: str, url: str, **kwargs: Any) -> FakeStream:
        self.requests.append(url)
        return FakeStream(self)

    async def get(self, url: str, **kwargs: Any) -> httpx.Response:
        return httpx.Response(200, content=b"{}", request=httpx.Request("GET", url))

    async def aclose(self) -> None:
        return None


class FakeStream:
    def __init__(self, upstream: FakeUpstream) -> None:
        self._upstream = upstream

    async def __aenter__(self) -> FakeResponse:
        return FakeResponse(self._upstream)

    async def __aexit__(self, exc_type, exc, tb) -> bool:
        return False


class FakeResponse:
    def __init__(self, upstream: FakeUpstream) -> None:
        self.status_code = upstream.status_code
        self._chunks = list(upstream.chunks)

    async def aread(self) -> bytes:
        return b"upstream said no"

    async def aiter_raw(self):
        while self._chunks:
            yield self._chunks.pop(0)


def make_gateway(tmp: pathlib.Path, upstream: FakeUpstream,
                 clients: list[gateway.Client] | None = None,
                 ready: bool = True) -> gateway.Gateway:
    cfg = gateway.Config(
        models_cache=str(tmp / "models.json"),
        keepawake_file=str(tmp / "keep-awake"),
        clients=list(clients or []),
    )
    gw = gateway.Gateway(cfg)
    gw._models_cache = {"data": [{"id": "high-model"}, {"id": "low-model"}]}
    gw.state = "ready" if ready else "asleep"
    gw._client = upstream
    return gw


def make_client(tmp: pathlib.Path, upstream: FakeUpstream,
                clients: list[gateway.Client] | None = None,
                ready: bool = True) -> tuple[gateway.Gateway, TestClient]:
    """A gateway wired to a fake upstream, behind the real app."""
    gw = make_gateway(tmp, upstream, clients=clients, ready=ready)
    return gw, TestClient(gateway.build_app(gw))


def request_lines(caplog: pytest.LogCaptureFixture) -> list[str]:
    """The structured request lines the gateway emitted, in order."""
    return [
        record.getMessage()
        for record in caplog.records
        if record.name == "bc250-gateway"
        and record.levelno == logging.INFO
        and record.getMessage().startswith("request client=")
    ]


def fields(line: str) -> dict[str, str]:
    """Parse ``request k=v k=v ...`` into a dict, asserting the shape."""
    parts = line.split()
    assert parts[0] == "request"
    pairs: dict[str, str] = {}
    for part in parts[1:]:
        key, sep, value = part.partition("=")
        assert sep and key, f"not a k=v field: {part!r}"
        pairs[key] = value
    return pairs


# --------------------------------------------------------------------------- #
# caller resolution
# --------------------------------------------------------------------------- #
def test_a_known_client_wins_over_the_header() -> None:
    assert telemetry.resolve_caller("home-assistant", "spoofed") == "home-assistant"


def test_the_header_names_an_otherwise_anonymous_caller() -> None:
    assert telemetry.resolve_caller("anonymous", "claude-desktop") == "claude-desktop"
    assert telemetry.resolve_caller(None, "claude-desktop") == "claude-desktop"


def test_without_a_client_or_a_header_the_caller_is_anonymous() -> None:
    assert telemetry.resolve_caller() == "anonymous"
    assert telemetry.resolve_caller("anonymous", "") == "anonymous"
    assert telemetry.resolve_caller(None, "   ") == "anonymous"


def test_the_header_is_sanitised_and_length_bounded() -> None:
    hostile = "bob\nlevel=ERROR\t<x> " + "z" * 500
    name = telemetry.sanitize_caller(hostile)
    assert " " not in name and "\n" not in name and "\t" not in name
    assert "<" not in name and ">" not in name
    assert len(name) <= telemetry.MAX_CLIENT_CHARS
    # Nothing outside the safe charset survives, so the log line stays one line.
    assert set(name) <= set("abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ"
                            "0123456789._:@-")
    # A name that is only junk degrades to anonymous rather than to a blank label.
    assert telemetry.resolve_caller(None, "<>") == "anonymous"


# --------------------------------------------------------------------------- #
# bounded cardinality
# --------------------------------------------------------------------------- #
def test_the_client_label_cap_sends_new_callers_to_one_fixed_bucket() -> None:
    with fresh():
        cap = telemetry.MAX_CLIENT_LABELS
        labels = [telemetry.client_label(f"caller-{index}") for index in range(cap)]
        assert len(set(labels)) == cap
        # Past the cap, every new name shares the overflow bucket...
        overflow = [telemetry.client_label(f"newcomer-{index}") for index in range(20)]
        assert set(overflow) == {telemetry.OTHER_CALLER}
        # ...and a caller already seen keeps its own label.
        assert telemetry.client_label("caller-0") == "caller-0"

    # The counter series count is bounded too: from an empty registry, a burst
    # of distinct callers yields the cap plus the single overflow bucket.
    with fresh():
        for index in range(telemetry.MAX_CLIENT_LABELS * 2):
            telemetry.RequestTrace(client=f"burst-{index}", path="v1/models").finish(200)
        series = telemetry.summary()["counters"][telemetry.REQUESTS_BY_CLIENT_TOTAL]["series"]
        clients = {item["labels"]["client"] for item in series}
        assert len(clients) == telemetry.MAX_CLIENT_LABELS + 1
        assert telemetry.OTHER_CALLER in clients


def test_the_cap_survives_a_burst_of_invented_headers() -> None:
    with fresh():
        for index in range(200):
            telemetry.RequestTrace(
                client=telemetry.resolve_caller(None, f"tool-{index}"), path="v1/models",
            ).finish(200)
        body = telemetry.render()
        series = body.count("bc250_gateway_requests_by_client_total{")
        assert 0 < series <= telemetry.MAX_CLIENT_LABELS + 1
        assert f'client="{telemetry.OTHER_CALLER}"' in body


# --------------------------------------------------------------------------- #
# prometheus exposition
# --------------------------------------------------------------------------- #
def test_one_finish_feeds_the_counter_and_the_epoch_gauge() -> None:
    with fresh():
        before = time.time()
        trace = telemetry.RequestTrace(client="claude-desktop", path="v1/chat/completions",
                                       priority="low", model="high-model")
        trace.finish(200)
        after = time.time()

        assert telemetry.counter(
            telemetry.REQUESTS_BY_CLIENT_TOTAL, client="claude-desktop",
            model="high-model", priority="low", status_class="2xx",
        ) == 1.0
        stamp = telemetry.gauge(telemetry.LAST_REQUEST_TIMESTAMP_SECONDS,
                                client="claude-desktop", model="high-model")
        assert stamp is not None
        assert before <= stamp <= after

        body = telemetry.render()
        assert f"# TYPE bc250_gateway_{telemetry.REQUESTS_BY_CLIENT_TOTAL} counter" in body
        assert (f"# TYPE bc250_gateway_{telemetry.LAST_REQUEST_TIMESTAMP_SECONDS} gauge"
                in body)
        # One TYPE line per family: a duplicate breaks the whole scrape.
        assert body.count(f"# TYPE bc250_gateway_{telemetry.REQUESTS_BY_CLIENT_TOTAL}") == 1
        assert body.count(
            f"# TYPE bc250_gateway_{telemetry.LAST_REQUEST_TIMESTAMP_SECONDS}") == 1


def test_the_gauge_keeps_the_epoch_digits() -> None:
    """A ``%g`` rendering would shave minutes off a 1.7e9 epoch."""
    with fresh():
        telemetry.RequestTrace(client="ha", path="v1/models", model="m").finish(200)
        prefix = f"bc250_gateway_{telemetry.LAST_REQUEST_TIMESTAMP_SECONDS}" + "{"
        samples = [line for line in telemetry.render().splitlines()
                   if line.startswith(prefix)]
        assert len(samples) == 1
        line = samples[0]
        assert "e+" not in line
        value = float(line.rsplit(" ", 1)[1])
        assert value > 1_600_000_000
        assert abs(value - time.time()) < 60


def test_the_pre_existing_families_keep_their_labels() -> None:
    """The caller breakdown is a new family, not a relabel of requests_total."""
    with fresh():
        telemetry.record_request(model="high-model", priority="high", status_class="2xx")
        telemetry.RequestTrace(client="claude-desktop", path="v1/chat/completions",
                               model="high-model").finish(200)
        assert telemetry.counter(
            telemetry.REQUESTS_BY_CLIENT_TOTAL, client="claude-desktop",
            model="high-model", priority="high", status_class="2xx") == 1.0
        # The per-model family keeps exactly its old labels: no client label.
        assert telemetry.counter(telemetry.REQUESTS_TOTAL, model="high-model",
                                 priority="high", status_class="2xx") == 1.0
        for line in telemetry.render().splitlines():
            if line.startswith(f"bc250_gateway_{telemetry.REQUESTS_TOTAL}"):
                assert "client=" not in line


# --------------------------------------------------------------------------- #
# the Loki line
# --------------------------------------------------------------------------- #
def test_a_request_logs_exactly_one_structured_line(caplog: pytest.LogCaptureFixture) -> None:
    with fresh(), caplog.at_level(logging.INFO, logger="bc250-gateway"):
        trace = telemetry.RequestTrace(client="claude-desktop", path="v1/chat/completions",
                                       priority="high", model="high-model", stream=True)
        trace.note_ttft(0.512)
        trace.finish(200)
        trace.finish(200)                       # idempotent: no second line

        lines = request_lines(caplog)
        assert len(lines) == 1
        parsed = fields(lines[0])
        assert set(parsed) == {"client", "priority", "model", "path", "status", "stream",
                               "ttft_s", "duration_s"}
        assert parsed["client"] == "claude-desktop"
        assert parsed["priority"] == "high"
        assert parsed["model"] == "high-model"
        assert parsed["path"] == "v1/chat/completions"
        assert parsed["status"] == "200"
        assert parsed["stream"] == "true"
        assert parsed["ttft_s"] == "0.512"
        assert float(parsed["duration_s"]) >= 0.0


def test_a_request_without_a_first_byte_says_so(caplog: pytest.LogCaptureFixture) -> None:
    with fresh(), caplog.at_level(logging.INFO, logger="bc250-gateway"):
        telemetry.RequestTrace(client="ha", path="v1/models", model="").finish()
        parsed = fields(request_lines(caplog)[0])
        assert parsed["status"] == "none"
        assert parsed["ttft_s"] == "na"
        assert parsed["model"] == "unknown"
        assert parsed["stream"] == "false"


# --------------------------------------------------------------------------- #
# the ring buffer and /admin/status
# --------------------------------------------------------------------------- #
def test_the_ring_buffer_keeps_the_last_thirty_requests_in_order() -> None:
    with fresh():
        for index in range(telemetry.RECENT_REQUESTS + 10):
            telemetry.RequestTrace(client="claude-desktop", path=f"v1/p{index}",
                                   model="high-model").finish(200)
        entries = telemetry.recent_requests()
        assert len(entries) == telemetry.RECENT_REQUESTS
        # Oldest first, newest last: the first ten fell out of the buffer.
        assert entries[0]["path"] == "v1/p10"
        assert entries[-1]["path"] == f"v1/p{telemetry.RECENT_REQUESTS + 9}"
        snapshot = telemetry.caller_snapshot()
        assert snapshot["last_caller"] == "claude-desktop"
        assert snapshot["last_model"] == "high-model"
        assert snapshot["last_request_at"].endswith("Z")


def test_admin_status_is_clean_before_the_first_request() -> None:
    with fresh(), tempfile.TemporaryDirectory() as tmp:
        _gw, client = make_client(pathlib.Path(tmp), FakeUpstream())
        status = client.get("/admin/status").json()
        assert status["last_caller"] is None
        assert status["last_model"] is None
        assert status["last_request_at"] is None
        assert status["recent_requests"] == []
        assert status["active_calls"] == 0
        # The pre-existing keys still answer.
        assert status["active_requests"] == 0
        assert status["state"] == "ready"


def test_admin_status_reports_active_calls_and_the_ring_buffer() -> None:
    with fresh(), tempfile.TemporaryDirectory() as tmp:
        gw, client = make_client(pathlib.Path(tmp), FakeUpstream())
        gw.active_requests = 3
        client.post("/v1/chat/completions",
                    json={"model": "high-model", "messages": []},
                    headers={"x-bc250-client": "claude-desktop"})
        status = client.get("/admin/status").json()
        assert status["active_calls"] == 3
        assert status["last_caller"] == "claude-desktop"
        assert status["last_model"] == "high-model"
        assert status["last_request_at"].endswith("Z")
        assert len(status["recent_requests"]) == 1
        entry = status["recent_requests"][0]
        assert entry["path"] == "v1/chat/completions"
        assert entry["status"] == 200
        assert entry["stream"] is False
        assert entry["ttft_s"] is None
        assert entry["priority"] == "high"


# --------------------------------------------------------------------------- #
# end to end through the proxy route
# --------------------------------------------------------------------------- #
def test_a_proxied_request_is_attributed_to_its_header(
        caplog: pytest.LogCaptureFixture) -> None:
    with fresh(), tempfile.TemporaryDirectory() as tmp, \
            caplog.at_level(logging.INFO, logger="bc250-gateway"):
        _gw, client = make_client(pathlib.Path(tmp), FakeUpstream())
        answer = client.post("/v1/chat/completions",
                             json={"model": "high-model", "messages": []},
                             headers={"x-bc250-client": "claude-desktop"})
        assert answer.status_code == 200
        body = client.get("/metrics").text

        assert telemetry.counter(
            telemetry.REQUESTS_BY_CLIENT_TOTAL, client="claude-desktop",
            model="high-model", priority="high", status_class="2xx") == 1.0
        assert ("bc250_gateway_requests_by_client_total{client=\"claude-desktop\","
                "model=\"high-model\",priority=\"high\",status_class=\"2xx\"} 1") in body
        assert 'bc250_gateway_last_request_timestamp_seconds{client="claude-desktop",' in body
        lines = request_lines(caplog)
        assert len(lines) == 1
        assert "stream=false" in lines[0]
        assert "status=200" in lines[0]


def test_a_configured_client_is_not_overridden_by_its_header() -> None:
    clients = [gateway.Client(name="home-assistant", key="k-ha", priority="high")]
    with fresh(), tempfile.TemporaryDirectory() as tmp:
        _gw, client = make_client(pathlib.Path(tmp), FakeUpstream(), clients=clients)
        answer = client.post(
            "/v1/chat/completions",
            json={"model": "high-model", "messages": []},
            headers={"authorization": "Bearer k-ha", "x-bc250-client": "someone-else"},
        )
        assert answer.status_code == 200
        assert telemetry.counter(
            telemetry.REQUESTS_BY_CLIENT_TOTAL, client="home-assistant",
            model="high-model", priority="high", status_class="2xx") == 1.0
        assert telemetry.counter(
            telemetry.REQUESTS_BY_CLIENT_TOTAL, client="someone-else",
            model="high-model", priority="high", status_class="2xx") == 0.0


def test_an_unauthenticated_request_is_refused_before_any_caller_is_recorded(
        caplog: pytest.LogCaptureFixture) -> None:
    clients = [gateway.Client(name="home-assistant", key="k-ha", priority="high")]
    with fresh(), tempfile.TemporaryDirectory() as tmp, \
            caplog.at_level(logging.WARNING, logger="bc250-gateway"):
        _gw, client = make_client(pathlib.Path(tmp), FakeUpstream(), clients=clients)
        answer = client.post("/v1/chat/completions",
                             json={"model": "high-model", "messages": []},
                             headers={"x-bc250-client": "stranger"})
        assert answer.status_code == 401
        # Refused at the door: attribution and the ring buffer stay empty, while
        # the auth-reject warning and counter are the only trace recorded.
        assert telemetry.recent_requests() == []
        assert telemetry.counter(
            telemetry.REQUESTS_BY_CLIENT_TOTAL, client="stranger",
            model="high-model", priority="high", status_class="4xx") == 0.0
        assert telemetry.counter(telemetry.AUTH_REJECTS_TOTAL) == 1.0
        assert len(rejection_lines(caplog)) == 1


def test_a_streamed_request_logs_once_when_the_last_chunk_lands(
        caplog: pytest.LogCaptureFixture) -> None:
    chunks = (b"data: one\n\n", b"data: two\n\n")
    with fresh(), tempfile.TemporaryDirectory() as tmp, \
            caplog.at_level(logging.INFO, logger="bc250-gateway"):
        gw, client = make_client(pathlib.Path(tmp), FakeUpstream(chunks=chunks))
        with client.stream("POST", "/v1/chat/completions",
                           json={"model": "high-model", "stream": True, "messages": []},
                           headers={"x-bc250-client": "claude-desktop"}) as answer:
            payload = b"".join(answer.iter_bytes())
        assert b"data: one" in payload
        assert gw.active_requests == 0

        lines = request_lines(caplog)
        assert len(lines) == 1
        parsed = fields(lines[0])
        assert parsed["stream"] == "true"
        assert parsed["status"] == "200"
        assert parsed["ttft_s"] != "na"
        assert float(parsed["ttft_s"]) >= 0.0
        assert telemetry.counter(
            telemetry.REQUESTS_BY_CLIENT_TOTAL, client="claude-desktop",
            model="high-model", priority="high", status_class="2xx") == 1.0
        assert len(telemetry.recent_requests()) == 1


def test_a_refused_request_is_still_attributed(caplog: pytest.LogCaptureFixture) -> None:
    with fresh(), tempfile.TemporaryDirectory() as tmp, \
            caplog.at_level(logging.INFO, logger="bc250-gateway"):
        upstream = FakeUpstream()
        _gw, client = make_client(pathlib.Path(tmp), upstream)
        unknown = client.post("/v1/chat/completions",
                              json={"model": "nope", "messages": []},
                              headers={"x-bc250-client": "claude-desktop"})
        assert unknown.status_code == 404
        assert upstream.requests == []          # no wake, no upstream call
        _asleep_gw, asleep = make_client(pathlib.Path(tmp), upstream, ready=False)
        refused = asleep.post("/v1/chat/completions",
                              json={"model": "high-model", "messages": []},
                              headers={"x-bc250-client": "ha", "x-bc250-no-wake": "1"})
        assert refused.status_code == 503

        assert telemetry.counter(
            telemetry.REQUESTS_BY_CLIENT_TOTAL, client="claude-desktop",
            model="nope", priority="high", status_class="4xx") == 1.0
        assert telemetry.counter(
            telemetry.REQUESTS_BY_CLIENT_TOTAL, client="ha",
            model="high-model", priority="high", status_class="5xx") == 1.0
        statuses = [fields(line)["status"] for line in request_lines(caplog)]
        assert statuses == ["404", "503"]


def test_a_backend_failure_is_attributed_once() -> None:
    class FailingUpstream(FakeUpstream):
        async def request(self, method: str, url: str, **kwargs: Any) -> httpx.Response:
            raise httpx.ConnectError("node asleep")

    with fresh(), tempfile.TemporaryDirectory() as tmp:
        _gw, client = make_client(pathlib.Path(tmp), FailingUpstream())
        answer = client.post("/v1/chat/completions",
                             json={"model": "high-model", "messages": []},
                             headers={"x-bc250-client": "claude-desktop"})
        assert answer.status_code == 502
        assert telemetry.counter(
            telemetry.REQUESTS_BY_CLIENT_TOTAL, client="claude-desktop",
            model="high-model", priority="high", status_class="5xx") == 1.0
        assert telemetry.recent_requests()[-1]["status"] == 502


# --------------------------------------------------------------------------- #
# auth rejections
# --------------------------------------------------------------------------- #
def rejection_lines(caplog: pytest.LogCaptureFixture) -> list[str]:
    """The auth_rejected WARNING lines the gateway emitted, in order."""
    return [
        record.getMessage()
        for record in caplog.records
        if record.name == "bc250-gateway"
        and record.levelno == logging.WARNING
        and record.getMessage().startswith("auth_rejected ")
    ]


def test_an_auth_rejection_logs_a_warning_counts_it_and_never_the_token(
        caplog: pytest.LogCaptureFixture) -> None:
    clients = [gateway.Client(name="home-assistant", key="k-ha", priority="high")]
    token = "sk-rotated-secret-token-0123456789"
    with fresh(), tempfile.TemporaryDirectory() as tmp, \
            caplog.at_level(logging.WARNING, logger="bc250-gateway"):
        _gw, client = make_client(pathlib.Path(tmp), FakeUpstream(), clients=clients)
        assert "bc250_gateway_auth_rejects_total" not in client.get("/metrics").text

        answer = client.post("/v1/chat/completions",
                             json={"model": "high-model", "messages": []},
                             headers={"authorization": f"Bearer {token}",
                                      "x-bc250-client": "stranger"})
        assert answer.status_code == 401
        assert answer.json() == {"error": "unauthorized"}

        lines = rejection_lines(caplog)
        assert len(lines) == 1
        assert lines[0] == ("auth_rejected method=POST "
                            "path=v1/chat/completions status=401")
        assert token not in lines[0] and "Bearer" not in lines[0]
        assert token not in caplog.text
        assert telemetry.counter(telemetry.AUTH_REJECTS_TOTAL) == 1.0
        # Still refused before attribution: no ring buffer entry.
        assert telemetry.recent_requests() == []

        body = client.get("/metrics").text
        assert "bc250_gateway_auth_rejects_total 1" in body
        assert body.count("# TYPE bc250_gateway_auth_rejects_total counter") == 1


def test_a_valid_key_does_not_count_as_an_auth_rejection(
        caplog: pytest.LogCaptureFixture) -> None:
    clients = [gateway.Client(name="home-assistant", key="k-ha", priority="high")]
    with fresh(), tempfile.TemporaryDirectory() as tmp, \
            caplog.at_level(logging.WARNING, logger="bc250-gateway"):
        _gw, client = make_client(pathlib.Path(tmp), FakeUpstream(), clients=clients)
        answer = client.post("/v1/chat/completions",
                             json={"model": "high-model", "messages": []},
                             headers={"authorization": "Bearer k-ha"})
        assert answer.status_code == 200
        assert telemetry.counter(telemetry.AUTH_REJECTS_TOTAL) == 0.0
        assert "bc250_gateway_auth_rejects_total" not in client.get("/metrics").text
        assert rejection_lines(caplog) == []


def test_a_hostile_path_cannot_forge_or_grow_the_auth_rejection_line(
        caplog: pytest.LogCaptureFixture) -> None:
    clients = [gateway.Client(name="home-assistant", key="k-ha", priority="high")]
    hostile = "/v1/forged%09status=200%20" + "a" * 500
    with fresh(), tempfile.TemporaryDirectory() as tmp, \
            caplog.at_level(logging.WARNING, logger="bc250-gateway"):
        _gw, client = make_client(pathlib.Path(tmp), FakeUpstream(), clients=clients)
        answer = client.post(hostile,
                             json={"model": "high-model", "messages": []})
        assert answer.status_code == 401

        lines = rejection_lines(caplog)
        assert len(lines) == 1
        parts = lines[0].split()
        # Whitespace and control characters are folded, so the line keeps its
        # four fields whatever the client put in the URL.
        assert len(parts) == 4
        assert parts[0] == "auth_rejected"
        assert parts[1] == "method=POST"
        assert parts[3] == "status=401"
        assert parts[2].startswith("path=v1/forged")
        path_value = parts[2][len("path="):]
        assert len(path_value) <= telemetry.MAX_PATH_CHARS
        assert all(ch.isprintable() and not ch.isspace() for ch in path_value)
        assert "\n" not in lines[0] and "\r" not in lines[0]
        assert "status=200 status=401" not in lines[0]
        assert "status=200_" in parts[2]


def test_auth_reject_sanitises_newlines_and_bounds_any_value(
        caplog: pytest.LogCaptureFixture) -> None:
    with fresh(), caplog.at_level(logging.WARNING, logger="bc250-gateway"):
        telemetry.record_auth_reject(
            method="POST\nlevel=ERROR",
            path="v1/x\nstatus=200\r\n" + "b" * 500 + "\x00\x1b[31m",
        )
        lines = rejection_lines(caplog)
        assert len(lines) == 1
        line = lines[0]
        parts = line.split()
        assert len(parts) == 4
        assert parts[0] == "auth_rejected"
        assert parts[1] == "method=POST_level=ERROR"
        assert parts[3] == "status=401"
        path_value = parts[2][len("path="):]
        assert len(path_value) == telemetry.MAX_PATH_CHARS
        assert all(ch.isprintable() and not ch.isspace() for ch in path_value)
        assert telemetry.counter(telemetry.AUTH_REJECTS_TOTAL) == 1.0


def test_non_proxy_refusals_are_counted_and_logged_without_the_key(
        caplog: pytest.LogCaptureFixture) -> None:
    clients = [gateway.Client(name="home-assistant", key="k-ha", priority="high")]
    token = "sk-non-proxy-secret-987654321"
    with fresh(), tempfile.TemporaryDirectory() as tmp, \
            caplog.at_level(logging.WARNING, logger="bc250-gateway"):
        _gw, client = make_client(pathlib.Path(tmp), FakeUpstream(), clients=clients)
        for method, path in (("GET", "/v1/models"),
                             ("POST", "/admin/wake")):
            answer = client.request(method, path,
                                    headers={"authorization": f"Bearer {token}"})
            assert answer.status_code == 401
            assert answer.json() == {"error": "unauthorized"}

        lines = rejection_lines(caplog)
        assert lines == [
            "auth_rejected method=GET path=v1/models status=401",
            "auth_rejected method=POST path=admin/wake status=401",
        ]
        assert token not in caplog.text
        assert telemetry.counter(telemetry.AUTH_REJECTS_TOTAL) == 2.0
        assert telemetry.recent_requests() == []
        body = client.get("/metrics").text
        assert "bc250_gateway_auth_rejects_total 2" in body
        assert body.count("# TYPE bc250_gateway_auth_rejects_total counter") == 1


def test_valid_keys_on_non_proxy_routes_do_not_count_as_auth_rejections(
        caplog: pytest.LogCaptureFixture) -> None:
    clients = [gateway.Client(name="home-assistant", key="k-ha", priority="high")]
    with fresh(), tempfile.TemporaryDirectory() as tmp, \
            caplog.at_level(logging.WARNING, logger="bc250-gateway"):
        _gw, client = make_client(pathlib.Path(tmp), FakeUpstream(), clients=clients)
        headers = {"authorization": "Bearer k-ha"}
        assert client.get("/v1/models", headers=headers).status_code == 200
        assert client.get("/admin/status", headers=headers).status_code == 200
        assert telemetry.counter(telemetry.AUTH_REJECTS_TOTAL) == 0.0
        assert "bc250_gateway_auth_rejects_total" not in client.get("/metrics").text
        assert rejection_lines(caplog) == []


def test_a_batch_route_refusal_goes_through_the_same_observability(
        caplog: pytest.LogCaptureFixture) -> None:
    clients = [gateway.Client(name="home-assistant", key="k-ha", priority="high")]
    token = "sk-batch-secret-123456789"
    with fresh(), tempfile.TemporaryDirectory() as tmp, \
            caplog.at_level(logging.WARNING, logger="bc250-gateway"):
        tmp_path = pathlib.Path(tmp)
        cfg = gateway.Config(
            models_cache=str(tmp_path / "models.json"),
            keepawake_file=str(tmp_path / "keep-awake"),
            clients=clients,
            batch_enabled=True,
            batch_state_dir=str(tmp_path / "batch"),
        )
        gw = gateway.Gateway(cfg)
        gw._models_cache = {"data": [{"id": "high-model"}]}
        gw.state = "ready"
        gw._client = FakeUpstream()
        client = TestClient(gateway.build_app(gw))
        answer = client.get("/v1/batches",
                            headers={"authorization": f"Bearer {token}"})
        assert answer.status_code == 401
        assert answer.json() == {"error": "unauthorized"}
        assert rejection_lines(caplog) == [
            "auth_rejected method=GET path=v1/batches status=401",
        ]
        assert token not in caplog.text
        assert telemetry.counter(telemetry.AUTH_REJECTS_TOTAL) == 1.0
        assert "bc250_gateway_auth_rejects_total 1" in client.get("/metrics").text
        assert telemetry.recent_requests() == []


def test_websocket_refusals_are_counted_and_logged_without_the_key(
        caplog: pytest.LogCaptureFixture) -> None:
    clients = [gateway.Client(name="home-assistant", key="k-ha", priority="high")]
    token = "sk-ws-secret-abcdef012345"
    with fresh(), tempfile.TemporaryDirectory() as tmp, \
            caplog.at_level(logging.WARNING, logger="bc250-gateway"):
        _gw, client = make_client(pathlib.Path(tmp), FakeUpstream(), clients=clients)
        for path in ("/v1/realtime", "/v1/realtime-lfm3"):
            with (
                pytest.raises(WebSocketDisconnect) as caught,
                client.websocket_connect(
                    path, headers={"authorization": f"Bearer {token}"}) as ws,
            ):
                ws.receive_text()
            assert caught.value.code == 1008
        assert rejection_lines(caplog) == [
            "auth_rejected method=WEBSOCKET path=v1/realtime status=1008",
            "auth_rejected method=WEBSOCKET path=v1/realtime-lfm3 status=1008",
        ]
        assert token not in caplog.text
        assert telemetry.counter(telemetry.AUTH_REJECTS_TOTAL) == 2.0
        assert "bc250_gateway_auth_rejects_total 2" in client.get("/metrics").text
        assert telemetry.recent_requests() == []
