"""Focused tests for maintenance mode (enable, release, TTL, deferral, restore)."""
from __future__ import annotations

import asyncio
import contextlib
import json
import pathlib
import sys
import tempfile
import time
from datetime import datetime

import httpx
import pytest
from fastapi.testclient import TestClient
from starlette.websockets import WebSocketDisconnect

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
import gateway  # noqa: E402
from maintenance import MAX_TTL_S  # noqa: E402


@contextlib.contextmanager
def make_app(**overrides):
    with tempfile.TemporaryDirectory() as tmp:
        root = pathlib.Path(tmp)
        cfg = gateway.Config(
            models_cache=str(root / "models.json"),
            keepawake_file=str(root / "keep-awake"),
            **overrides,
        )
        gw = gateway.Gateway(cfg)
        gw._models_cache = {"data": [{"id": "high-model"}, {"id": "low-model"}]}
        app = gateway.build_app(gw)
        with TestClient(app) as client:
            yield gw, client


@contextlib.contextmanager
def make_mock_app(**overrides):
    """Gateway with a mocked upstream: `seen` is every path that reached it."""
    seen: list[str] = []

    async def handler(request: httpx.Request) -> httpx.Response:
        seen.append(request.url.path)
        return httpx.Response(200, json={"id": "ok", "choices": []})

    with tempfile.TemporaryDirectory() as tmp:
        root = pathlib.Path(tmp)
        cfg = gateway.Config(
            models_cache=str(root / "models.json"),
            keepawake_file=str(root / "keep-awake"),
            low_models={"low-model"},
            **overrides,
        )
        gw = gateway.Gateway(cfg)
        gw.state = "ready"
        gw.ready_since = time.monotonic()
        gw._models_cache = {"data": [{"id": "high-model"}, {"id": "low-model"}]}
        gw._client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
        app = gateway.build_app(gw)
        with TestClient(app) as client:
            yield gw, client, seen


def high_chat(client, model: str = "high-model", **headers) -> httpx.Response:
    return client.post(
        "/v1/chat/completions",
        json={"model": model, "messages": []},
        headers={"X-BC250-Priority": "high", **headers},
    )


def assert_deferred(r) -> None:
    assert r.status_code == 503, (r.status_code, r.text)
    body = r.json()
    assert body["error"]["type"] == "maintenance_deferred", body
    assert body["error"]["retry_after_s"] > 0, body
    assert body["retry_after_s"] == body["error"]["retry_after_s"], body
    assert int(r.headers["retry-after"]) == body["error"]["retry_after_s"], r.headers


def test_enable_status_and_validation() -> None:
    with make_app() as (gw, client):
        bad = [
            "{not json",
            json.dumps([]),
            json.dumps({}),
            json.dumps({"enabled": "yes"}),
            json.dumps({"enabled": True, "ttl_seconds": -1}),
            json.dumps({"enabled": True, "ttl_seconds": MAX_TTL_S + 1}),
            json.dumps({"enabled": True, "ttl_seconds": "60"}),
            json.dumps({"enabled": True, "reason": 5}),
        ]
        for body in bad:
            r = client.post("/admin/maintenance", content=body,
                            headers={"content-type": "application/json"})
            assert r.status_code == 400, (body, r.status_code, r.text)
        assert gw.maintenance.enabled is False
        assert gw.keep_awake() is False

        r = client.post("/admin/maintenance", json={"enabled": True, "reason": "upgrade"})
        assert r.status_code == 200
        m = r.json()
        assert m["enabled"] is True and m["reason"] == "upgrade"
        started = datetime.fromisoformat(m["enabled_at"].replace("Z", "+00:00"))
        ends = datetime.fromisoformat(m["expires_at"].replace("Z", "+00:00"))
        assert (ends - started).total_seconds() == 7200
        assert gw.keep_awake() is True

        status = client.get("/admin/status").json()["maintenance"]
        assert status["enabled"] is True and status["reason"] == "upgrade"
        assert status["enabled_at"] == m["enabled_at"]
        assert status["expires_at"] == m["expires_at"]
        assert "bc250_gateway_maintenance 1" in client.get("/metrics").text

        r = client.post("/admin/maintenance",
                        json={"enabled": True, "reason": "max", "ttl_seconds": MAX_TTL_S})
        assert r.status_code == 200
        assert gw.maintenance.reason == "max"
        assert gw.maintenance.saved_keep_awake is False  # snapshot not overwritten


def test_disable_restores_keep_awake() -> None:
    with make_app() as (gw, client):
        assert client.post("/admin/keep-awake", json={"enabled": True}).status_code == 200
        assert gw.keep_awake() is True
        assert client.post("/admin/maintenance",
                           json={"enabled": True, "reason": "m"}).status_code == 200
        assert gw.keep_awake() is True
        r = client.post("/admin/maintenance", json={"enabled": False})
        assert r.status_code == 200 and r.json()["enabled"] is False
        assert gw.keep_awake() is True
        assert pathlib.Path(gw.cfg.keepawake_file).read_text().strip() == "1"

    with make_app() as (gw, client):
        assert gw.keep_awake() is False
        assert client.post("/admin/maintenance",
                           json={"enabled": True, "reason": "m"}).status_code == 200
        assert gw.keep_awake() is True
        assert client.post("/admin/maintenance", json={"enabled": False}).status_code == 200
        assert gw.keep_awake() is False
        assert pathlib.Path(gw.cfg.keepawake_file).read_text().strip() == "0"


def test_ttl_expiry_on_read() -> None:
    with make_app() as (gw, client):
        assert client.post("/admin/maintenance", json={
            "enabled": True, "reason": "short", "ttl_seconds": 0.05,
        }).status_code == 200
        assert gw.maintenance.enabled is True
        time.sleep(0.12)
        status = client.get("/admin/status").json()
        assert status["maintenance"]["enabled"] is False
        assert status["keep_awake"] is False
        assert gw.keep_awake() is False
        assert pathlib.Path(gw.cfg.keepawake_file).read_text().strip() == "0"


async def test_ttl_expiry_without_request() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        root = pathlib.Path(tmp)
        cfg = gateway.Config(
            models_cache=str(root / "models.json"),
            keepawake_file=str(root / "keep-awake"),
            backend_url="http://127.0.0.1:1",
            health_timeout=0.05,
            monitor_interval=0.01,
        )
        gw = gateway.Gateway(cfg)
        assert gw.keep_awake() is False
        gw.enable_maintenance("upgrade", 0.05)
        assert gw.keep_awake() is True

        task = asyncio.create_task(gw.monitor_loop())
        try:
            async def wait_for_expiry() -> bool:
                for _ in range(300):
                    if not gw.maintenance.enabled:
                        return True
                    await asyncio.sleep(0.01)
                return False

            assert await asyncio.wait_for(wait_for_expiry(), 5.0)
        finally:
            task.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await task

        assert gw.maintenance.enabled is False
        assert gw.maintenance.status()["expires_at"] is None
        assert gw.keep_awake() is False
        assert pathlib.Path(cfg.keepawake_file).read_text().strip() == "0"


def test_low_and_batch_deferral() -> None:
    with make_app(batch_enabled=True, low_models={"low-model"}) as (gw, client):
        assert client.post("/admin/maintenance", json={
            "enabled": True, "reason": "maintenance window",
        }).status_code == 200
        gw.state = "ready"  # normally low work is admitted opportunistically

        assert_deferred(client.post(
            "/v1/chat/completions",
            json={"model": "high-model", "messages": [{"role": "user", "content": "hi"}]},
            headers={"X-BC250-Priority": "low"},
        ))
        assert_deferred(client.post(
            "/v1/chat/completions",
            json={"model": "low-model", "messages": []},
        ))
        assert_deferred(client.post(
            "/batch/v1/chat/completions",
            json={"model": "high-model", "messages": []},
        ))
        line = (b'{"custom_id":"1","method":"POST","url":"/v1/chat/completions",'
                b'"body":{"model":"low-model","messages":[]}}\n')
        assert_deferred(client.post(
            "/v1/files", files={"file": ("batch.jsonl", line, "application/json")},
            data={"purpose": "batch"},
        ))
        assert_deferred(client.post("/v1/batches", json={"input_file_id": "file_x"}))
        assert_deferred(client.get("/v1/batches"))
        assert_deferred(client.get("/v1/files/file_x"))
        assert_deferred(client.get("/v1/batches/batch_x"))
        assert_deferred(client.post("/v1/batches/batch_x/cancel"))
        # /v1/models can wake the node on a cold cache: it obeys the gate too.
        assert_deferred(client.get("/v1/models"))

        assert gw.wakes == 0
        assert gw.requests_by_priority == {"high": 0, "low": 0}
        # Only the two chat requests were low-priority; the batch endpoints and
        # /v1/models keep the low counter untouched even though they defer.
        assert gw.low_deferred_rejects == 2
        assert gw.maintenance.deferred_rejects == gw.maintenance_deferred_rejects >= 2


def test_high_priority_deferred_during_maintenance() -> None:
    with make_mock_app() as (gw, client, seen):
        assert client.post("/admin/maintenance", json={
            "enabled": True, "reason": "m",
        }).status_code == 200

        r = high_chat(client)
        assert_deferred(r)
        assert r.headers["x-bc250-state"] == "ready"
        assert seen == []
        assert gw.requests_by_priority == {"high": 0, "low": 0}
        assert gw.low_deferred_rejects == 0
        assert gw.maintenance.deferred_rejects == 1
        assert gw.maintenance_deferred_rejects == 1
        assert gw.unknown_model_rejects == 0
        assert gw.no_wake_rejects == 0
        assert gw.wakes == 0
        assert gw.maintenance.enabled is True

        # The gate runs before model lookup: an unknown model cannot turn a
        # maintenance refusal into a 404 while the card is being serviced.
        assert_deferred(high_chat(client, model="not-a-model"))
        assert gw.unknown_model_rejects == 0
        assert seen == []


def test_release_restores_high_priority_pass_through() -> None:
    with make_mock_app() as (gw, client, seen):
        assert client.post("/admin/maintenance", json={
            "enabled": True, "reason": "m",
        }).status_code == 200
        assert_deferred(high_chat(client))
        assert seen == []

        r = client.post("/admin/maintenance", json={"enabled": False})
        assert r.status_code == 200 and r.json()["enabled"] is False

        r = high_chat(client)
        assert r.status_code == 200, r.text
        assert r.json()["id"] == "ok"
        assert seen == ["/v1/chat/completions"]
        assert gw.requests_by_priority["high"] == 1
        assert gw.maintenance_deferred_rejects == 1
        assert gw.keep_awake() is False


def test_ttl_expiry_restores_high_priority_pass_through() -> None:
    with make_mock_app() as (gw, client, seen):
        assert client.post("/admin/maintenance", json={
            "enabled": True, "reason": "short", "ttl_seconds": 0.2,
        }).status_code == 200
        assert_deferred(high_chat(client))
        assert seen == []

        time.sleep(0.35)
        status = client.get("/admin/status").json()
        assert status["maintenance"]["enabled"] is False
        assert status["keep_awake"] is False

        r = high_chat(client)
        assert r.status_code == 200, r.text
        assert seen == ["/v1/chat/completions"]
        assert gw.requests_by_priority["high"] == 1
        assert gw.keep_awake() is False


def test_admin_health_and_metrics_stay_reachable() -> None:
    with make_app() as (gw, client):
        assert client.post("/admin/maintenance", json={
            "enabled": True, "reason": "m",
        }).status_code == 200

        assert client.get("/health").status_code == 200
        metrics = client.get("/metrics")
        assert metrics.status_code == 200
        assert "bc250_gateway_maintenance 1" in metrics.text
        status = client.get("/admin/status")
        assert status.status_code == 200
        assert status.json()["maintenance"]["enabled"] is True

        # The CI can lift the flag even when every inference route is closed.
        assert client.post("/admin/maintenance", json={"enabled": False}).status_code == 200
        assert gw.maintenance.enabled is False


def test_realtime_websockets_deferred_during_maintenance() -> None:
    with make_app() as (gw, client):
        assert client.post("/admin/maintenance", json={
            "enabled": True, "reason": "m",
        }).status_code == 200
        for path in ("/v1/realtime", "/v1/realtime-lfm3"):
            with pytest.raises(WebSocketDisconnect) as caught, client.websocket_connect(path) as ws:
                ws.receive_text()
            assert caught.value.code == 1013, (path, caught.value.code)
            assert "maintenance" in caught.value.reason
        assert gw.wakes == 0
        assert gw.active_requests == 0
        assert gw.maintenance.deferred_rejects == 2
        assert gw.maintenance_deferred_rejects == 2
        assert gw.low_deferred_rejects == 0


def test_v1_path_variants_cannot_bypass_maintenance() -> None:
    with make_mock_app() as (gw, client, seen):
        assert client.post("/admin/maintenance", json={
            "enabled": True, "reason": "m",
        }).status_code == 200

        # Absolute URLs are required here: TestClient reads "//v1/..." as a
        # protocol-relative URL (host "v1", path "/chat/...") and would never
        # send the doubled slash to the gateway.
        for url in (
            "http://testserver//v1/chat/completions",
            "http://testserver/V1/chat/completions",
            "http://testserver//v1/models",
            "http://testserver/V1/models",
        ):
            if "models" in url:
                r = client.get(url)
            else:
                r = client.post(url, json={"model": "high-model", "messages": []},
                                headers={"X-BC250-Priority": "high"})
            assert_deferred(r)
            assert r.headers["x-bc250-state"] == "ready"

        assert seen == []
        assert gw.requests_by_priority == {"high": 0, "low": 0}
        assert gw.low_deferred_rejects == 0
        assert gw.maintenance.deferred_rejects == 4
        assert gw.maintenance_deferred_rejects == 4
        assert gw.unknown_model_rejects == 0
        assert gw.no_wake_rejects == 0
        assert gw.wakes == 0


def test_v1_path_variants_keep_their_upstream_url_outside_maintenance() -> None:
    with make_mock_app() as (gw, client, seen):
        for url in (
            "http://testserver//v1/chat/completions",
            "http://testserver/V1/chat/completions",
        ):
            r = client.post(url, json={"model": "high-model", "messages": []},
                            headers={"X-BC250-Priority": "high"})
            assert r.status_code == 200, r.text
            assert r.json()["id"] == "ok"
            assert r.headers["x-bc250-state"] == "ready"

        # Normalisation applies to the prefix tests only: the relayed path keeps
        # the client's original spelling, exactly as before the fix.
        assert seen == ["//v1/chat/completions", "/V1/chat/completions"]
        assert gw.requests_by_priority == {"high": 2, "low": 0}
        assert gw.maintenance.deferred_rejects == 0
        assert gw.low_deferred_rejects == 0
