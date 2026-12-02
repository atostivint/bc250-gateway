"""Tests for the OpenAI-compatible Files/Batches surface on the gateway."""
from __future__ import annotations

import io
import json
import time

from fastapi import FastAPI
from fastapi.testclient import TestClient

from batch_api import BatchManager, install


class FakeTicket:
    released = False

    def release(self) -> None:
        self.released = True


class FakeScheduler:
    enabled = True

    def __init__(self) -> None:
        self.ticket = FakeTicket()

    async def acquire(self, priority: str) -> FakeTicket:
        assert priority == "low"
        return self.ticket


class FakeResponse:
    status_code = 200

    def json(self) -> dict:
        return {"id": "chatcmpl-test", "choices": [{"message": {"content": "OK"}}],
                "usage": {"prompt_tokens": 3, "completion_tokens": 1}}


class FakeClient:
    def __init__(self) -> None:
        self.calls: list[dict] = []

    async def post(self, url: str, headers: dict, content: bytes, timeout) -> FakeResponse:
        self.calls.append({"url": url, "body": json.loads(content)})
        return FakeResponse()


class FakeGW:
    def __init__(self) -> None:
        self.sched = FakeScheduler()
        self._client = FakeClient()
        self.ready = True
        self.requests = 0
        self.last_low_request = 0.0

    async def check_low_admission(self):
        return True, 0, "opportunistic"

    async def ensure_ready(self) -> bool:
        return self.ready

    def note_request(self, priority: str) -> None:
        self.requests += 1

    async def note_backend_error(self, exc, where) -> None:
        raise AssertionError(f"unexpected backend error: {exc}")


class FakeCfg:
    backend_url = "http://backend:8080"
    batch_adapter_wait_s = 0.05
    batch_adapter_max_group = 2


def build(tmp_path):
    app = FastAPI()
    gw = FakeGW()
    manager = BatchManager(tmp_path / "batch", gw, FakeCfg(),
                           lambda request: object(),
                           lambda cfg, path, body: False)
    install(app, manager)
    return app, gw, manager


def test_batch_lifecycle(tmp_path) -> None:
    app, gw, manager = build(tmp_path)
    c = TestClient(app)
    line = {"custom_id": "chunk_0", "method": "POST", "url": "/v1/chat/completions",
            "body": {"model": "NVIDIA-Nemotron-3.5-Bolt-E4B-UD-Q4_K_XL",
                     "messages": [{"role": "user", "content": "bonjour"}]}}
    r = c.post("/v1/files", files={"file": ("batch.jsonl", json.dumps(line), "application/json")},
               data={"purpose": "batch"})
    assert r.status_code == 200, r.text
    file_id = r.json()["id"]
    assert r.json()["purpose"] == "batch"

    r = c.post("/v1/batches", json={"input_file_id": file_id,
                                     "endpoint": "/v1/chat/completions",
                                     "completion_window": "24h"})
    assert r.status_code == 200, r.text
    batch_id = r.json()["id"]
    assert r.json()["request_counts"] == {"total": 1, "completed": 0, "failed": 0}

    for _ in range(100):
        meta = c.get(f"/v1/batches/{batch_id}").json()
        if meta["status"] == "completed":
            break
        time.sleep(0.05)
    assert meta["status"] == "completed", meta
    assert meta["request_counts"] == {"total": 1, "completed": 1, "failed": 0}
    assert meta["output_file_id"]

    out = c.get(f"/v1/files/{meta['output_file_id']}/content").json()
    assert out["custom_id"] == "chunk_0"
    assert out["response"]["status_code"] == 200
    assert out["response"]["body"]["choices"][0]["message"]["content"] == "OK"
    assert gw.sched.ticket.released is True
    assert gw.requests == 1
    assert gw._client.calls[0]["url"] == "http://backend:8080/v1/chat/completions"


def test_transparent_adapter_groups_requests(tmp_path) -> None:
    app, gw, _manager = build(tmp_path)
    c = TestClient(app)
    r = c.post("/batch/v1/chat/completions",
               json={"model": "NVIDIA-Nemotron-3.5-Bolt-E4B-UD-Q4_K_XL",
                     "messages": [{"role": "user", "content": "bonjour"}]})
    assert r.status_code == 200, r.text
    assert r.json()["choices"][0]["message"]["content"] == "OK"
    assert gw.requests == 1


def test_rejects_bad_purpose_and_url(tmp_path) -> None:
    app, _gw, _manager = build(tmp_path)
    c = TestClient(app)
    line = {"custom_id": "x", "method": "POST", "url": "/v1/embeddings", "body": {}}
    r = c.post("/v1/files", files={"file": ("b.jsonl", json.dumps(line))}, data={"purpose": "batch"})
    assert r.status_code == 400
    line["url"] = "/v1/chat/completions"
    r = c.post("/v1/files", files={"file": ("b.jsonl", json.dumps(line))}, data={"purpose": "assistants"})
    assert r.status_code == 400
