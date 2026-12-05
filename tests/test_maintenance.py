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
from fastapi.testclient import TestClient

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

        assert gw.wakes == 0
        assert gw.requests_by_priority == {"high": 0, "low": 0}
        assert gw.maintenance.deferred_rejects >= 2


def test_high_priority_pass_through() -> None:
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
        )
        gw = gateway.Gateway(cfg)
        gw.state = "ready"
        gw.ready_since = time.monotonic()
        gw._models_cache = {"data": [{"id": "high-model"}, {"id": "low-model"}]}
        gw._client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
        app = gateway.build_app(gw)

        with TestClient(app) as client:
            assert client.post("/admin/maintenance", json={
                "enabled": True, "reason": "m",
            }).status_code == 200
            r = client.post(
                "/v1/chat/completions",
                json={"model": "high-model", "messages": []},
                headers={"X-BC250-Priority": "high"},
            )
            assert r.status_code == 200, r.text
            assert r.json()["id"] == "ok"
            assert seen == ["/v1/chat/completions"]
            assert gw.requests_by_priority["high"] == 1
            assert gw.maintenance.enabled is True
