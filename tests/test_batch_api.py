"""Tests for the OpenAI-compatible Files/Batches surface on the gateway."""
from __future__ import annotations

import asyncio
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
        raise AssertionError("batch worker must not use the request scheduler")


class FakeResponse:
    status_code = 200

    def json(self) -> dict:
        return {"id": "chatcmpl-test", "choices": [{"message": {"content": "OK"}}],
                "usage": {"prompt_tokens": 3, "completion_tokens": 1}}


class FakeClient:
    def __init__(self) -> None:
        self.calls: list[dict] = []
        self.active = 0
        self.max_active = 0

    async def post(self, url: str, headers: dict, content: bytes, timeout) -> FakeResponse:
        self.active += 1
        self.max_active = max(self.max_active, self.active)
        await asyncio.sleep(0.05)
        self.calls.append({"url": url, "body": json.loads(content)})
        self.active -= 1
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
    # The context manager keeps one event loop alive for the background task.
    app, gw, _manager = build(tmp_path)
    with TestClient(app) as c:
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
        assert gw.requests == 1
        assert gw._client.calls[0]["url"] == "http://backend:8080/v1/chat/completions"


def test_transparent_adapter_groups_requests(tmp_path) -> None:
    app, gw, _manager = build(tmp_path)
    with TestClient(app) as c:
        r = c.post("/batch/v1/chat/completions",
                   json={"model": "NVIDIA-Nemotron-3.5-Bolt-E4B-UD-Q4_K_XL",
                         "messages": [{"role": "user", "content": "bonjour"}]})
        assert r.status_code == 200, r.text
        assert r.json()["choices"][0]["message"]["content"] == "OK"
        assert gw.requests == 1


def test_rejects_bad_purpose_and_url(tmp_path) -> None:
    app, _gw, _manager = build(tmp_path)
    with TestClient(app) as c:
        line = {"custom_id": "x", "method": "POST", "url": "/v1/embeddings", "body": {}}
        r = c.post("/v1/files", files={"file": ("b.jsonl", json.dumps(line))}, data={"purpose": "batch"})
        assert r.status_code == 400
        line["url"] = "/v1/chat/completions"
        r = c.post("/v1/files", files={"file": ("b.jsonl", json.dumps(line))}, data={"purpose": "assistants"})
        assert r.status_code == 400


def test_batches_are_serialized(tmp_path) -> None:
    app, gw, manager = build(tmp_path)
    with TestClient(app) as c:
        ids = []
        for i in range(3):
            line = {"custom_id": f"c{i}", "method": "POST", "url": "/v1/chat/completions",
                    "body": {"messages": [{"role": "user", "content": "x"}]}}
            f = c.post("/v1/files", files={"file": ("b.jsonl", json.dumps(line))},
                       data={"purpose": "batch"}).json()["id"]
            b = c.post("/v1/batches", json={"input_file_id": f}).json()
            ids.append(b["id"])
        for _ in range(200):
            if all(manager._load_batch(i)["status"] == "completed" for i in ids):
                break
            time.sleep(0.05)
        assert all(manager._load_batch(i)["status"] == "completed" for i in ids)
        assert gw._client.max_active == 1
