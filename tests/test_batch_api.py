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

    async def ensure_ready(self, model: str | None = None) -> bool:
        return self.ready

    def note_request(self, priority: str) -> None:
        self.requests += 1

    async def note_backend_error(self, exc, where) -> None:
        raise AssertionError(f"unexpected backend error: {exc}")


class FakeCfg:
    backend_url = "http://backend:8080"
    batch_adapter_wait_s = 0.05
    batch_adapter_max_group = 2
    batch_adapter_result_timeout_s = 30.0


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


def test_reasoning_fn_receives_normalized_path_and_active_requests(tmp_path) -> None:
    from config import Config, apply_reasoning_defaults

    cfg = Config(reasoning_chat_template_disable={"qwen"})
    gw = FakeGW()
    gw.active_requests = 0
    seen_active: list[int] = []

    class TrackingClient(FakeClient):
        async def post(self, url: str, headers: dict, content: bytes, timeout) -> FakeResponse:
            seen_active.append(gw.active_requests)
            return await super().post(url, headers, content, timeout)

    gw._client = TrackingClient()
    app = FastAPI()
    manager = BatchManager(tmp_path / "batch", gw, cfg, lambda r: object(), apply_reasoning_defaults)
    install(app, manager)
    with TestClient(app) as c:
        line = {"custom_id": "r0", "method": "POST", "url": "/v1/chat/completions",
                "body": {"model": "qwen", "messages": [{"role": "user", "content": "hi"}]}}
        fid = c.post("/v1/files", files={"file": ("b.jsonl", json.dumps(line))}, data={"purpose": "batch"}).json()["id"]
        bid = c.post("/v1/batches", json={"input_file_id": fid, "endpoint": "/v1/chat/completions",
                                          "completion_window": "24h"}).json()["id"]
        for _ in range(100):
            meta = c.get(f"/v1/batches/{bid}").json()
            if meta["status"] == "completed":
                break
            time.sleep(0.02)
        assert meta["status"] == "completed"
        assert seen_active == [1]
        assert gw.active_requests == 0
        assert gw._client.calls[0]["body"]["chat_template_kwargs"] == {"enable_thinking": False}


def test_resume_skips_completed_items_without_double_counting(tmp_path) -> None:
    gw = FakeGW()
    manager = BatchManager(tmp_path / "batch", gw, FakeCfg(), lambda r: object(), lambda c, p, b: False)
    lines = [
        {"custom_id": f"c{i}", "method": "POST", "url": "/v1/chat/completions",
         "body": {"model": "m", "messages": [{"role": "user", "content": str(i)}]}}
        for i in range(2)
    ]
    fid = manager.create_file("in.jsonl", "batch", ("\n".join(json.dumps(x) for x in lines) + "\n").encode())["id"]
    out_id = "file_batchout_existing"
    manager._file_path(out_id).write_text(
        json.dumps({"id": "r0", "custom_id": "c0", "response": {"status_code": 200, "body": {"ok": 1}}, "error": None}) + "\n",
        encoding="utf-8",
    )
    bid = "batch_resume_test"
    manager._save_batch(bid, {
        "id": bid, "object": "batch", "status": "in_progress",
        "endpoint": "/v1/chat/completions", "completion_window": "24h",
        "input_file_id": fid, "output_file_id": out_id, "error_file_id": None,
        "created_at": int(time.time()), "in_progress_at": int(time.time()), "completed_at": None,
        "request_counts": {"total": 2, "completed": 1, "failed": 0},
    })

    asyncio.run(manager._run(bid))
    meta = manager._load_batch(bid)
    assert meta is not None
    assert meta["status"] == "completed"
    assert meta["request_counts"] == {"total": 2, "completed": 2, "failed": 0}
    assert len(gw._client.calls) == 1
    assert gw._client.calls[0]["body"]["messages"][0]["content"] == "1"


def test_path_traversal_list_and_cancel_and_model_grouping(tmp_path) -> None:
    app, gw, manager = build(tmp_path)
    with TestClient(app) as c:
        assert c.get("/v1/files/..secret").status_code == 400
        assert c.get("/v1/files/..secret/content").status_code == 400
        assert c.get("/v1/batches/..secret").status_code == 400
        assert c.post("/v1/batches/..secret/cancel").status_code == 400

        fid = manager.create_file("in.jsonl", "batch", (json.dumps({
            "custom_id": "x0", "method": "POST", "url": "/v1/chat/completions",
            "body": {"model": "m", "messages": [{"role": "user", "content": "hi"}]},
        }) + "\n").encode())["id"]
        bid = "batch_cancel_test"
        manager._save_batch(bid, {
            "id": bid, "object": "batch", "status": "in_progress",
            "endpoint": "/v1/chat/completions", "completion_window": "24h",
            "input_file_id": fid, "output_file_id": None, "error_file_id": None,
            "created_at": int(time.time()), "in_progress_at": int(time.time()), "completed_at": None,
            "request_counts": {"total": 1, "completed": 0, "failed": 0},
        })
        listed = c.get("/v1/batches").json()
        assert listed["object"] == "list"
        assert any(b["id"] == bid for b in listed["data"])
        cancelled = c.post(f"/v1/batches/{bid}/cancel").json()
        assert cancelled["status"] == "cancelled"

    gw2 = FakeGW()
    cfg2 = FakeCfg()
    cfg2.batch_adapter_max_group = 3
    mgr2 = BatchManager(tmp_path / "batch2", gw2, cfg2, lambda r: object(), lambda c, p, b: False)

    async def send_three():
        return await asyncio.gather(
            mgr2.chat_via_batch({"model": "model-b", "messages": []}),
            mgr2.chat_via_batch({"model": "model-a", "messages": []}),
            mgr2.chat_via_batch({"model": "model-b", "messages": []}),
        )

    results = asyncio.run(send_three())
    assert all(st == 200 for st, _, _ in results)
    assert [call["body"]["model"] for call in gw2._client.calls] == ["model-a", "model-b", "model-b"]


# -- regression: batch adapter under cancellation and load ------------------ #

def batch_meta(batch_id: str, file_id: str, total: int) -> dict:
    now = int(time.time())
    return {
        "id": batch_id, "object": "batch", "status": "in_progress",
        "endpoint": "/v1/chat/completions", "completion_window": "24h",
        "input_file_id": file_id, "output_file_id": None, "error_file_id": None,
        "created_at": now, "in_progress_at": now, "completed_at": None,
        "request_counts": {"total": total, "completed": 0, "failed": 0},
    }


def test_flush_cancellation_resolves_pending_futures(tmp_path) -> None:
    """A flush killed mid-batch must answer its callers instead of hanging."""

    class SlowClient(FakeClient):
        async def post(self, url: str, headers: dict, content: bytes, timeout) -> FakeResponse:
            await asyncio.sleep(0.2)
            return await super().post(url, headers, content, timeout)

    async def scenario() -> tuple[int, dict]:
        gw = FakeGW()
        gw._client = SlowClient()
        cfg = FakeCfg()
        cfg.batch_adapter_max_group = 1
        manager = BatchManager(tmp_path / "batch", gw, cfg,
                               lambda request: object(), lambda c, p, b: False)
        call = asyncio.create_task(manager.chat_via_batch({"model": "m", "messages": []}))
        for _ in range(200):
            await asyncio.sleep(0.005)
            if manager._flushes:
                break
        assert manager._flushes, "batch flush never started"
        for task in list(manager._flushes):
            task.cancel()
        status, payload, _headers = await asyncio.wait_for(call, timeout=5.0)
        return status, payload

    status, payload = asyncio.run(scenario())
    assert status == 502
    assert "cancel" in payload["error"]["message"]


def test_flush_cancelled_before_start_resolves_futures(tmp_path) -> None:
    """A flush cancelled before its first step has no finally: resolve anyway."""

    async def scenario() -> tuple[int, dict]:
        manager = BatchManager(tmp_path / "batch", FakeGW(), FakeCfg(),
                               lambda request: object(), lambda c, p, b: False)
        fut: asyncio.Future = asyncio.get_running_loop().create_future()
        manager._start_flush([({"model": "m"}, fut)])
        task = next(iter(manager._flushes))
        task.cancel()
        status, payload, _headers = await asyncio.wait_for(fut, timeout=2.0)
        return status, payload

    status, payload = asyncio.run(scenario())
    assert status == 502
    assert "cancel" in payload["error"]["message"]


def test_invalid_json_line_fails_batch_without_killing_worker(tmp_path) -> None:
    """A malformed input line must produce a row and a failed batch, not a crash."""
    gw = FakeGW()
    manager = BatchManager(tmp_path / "batch", gw, FakeCfg(),
                           lambda request: object(), lambda c, p, b: False)
    good = {"custom_id": "ok", "method": "POST", "url": "/v1/chat/completions",
            "body": {"model": "m", "messages": [{"role": "user", "content": "hi"}]}}
    fid = "file_bad_line"
    manager._file_path(fid).write_text(json.dumps(good) + "\n{not json\n", encoding="utf-8")
    bid = "batch_bad_line"
    manager._save_batch(bid, batch_meta(bid, fid, 2))

    asyncio.run(manager._run(bid))

    meta = manager._load_batch(bid)
    assert meta is not None
    assert meta["status"] == "failed"
    assert meta["request_counts"] == {"total": 2, "completed": 1, "failed": 1}
    assert meta["output_file_id"]
    rows = [
        json.loads(line)
        for line in manager._file_path(meta["output_file_id"]).read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    assert [row["custom_id"] for row in rows] == ["ok", "line_0001"]
    assert rows[1]["response"]["status_code"] == 400
    assert gw.requests == 1


def test_admission_is_not_serialized_by_run_lock(tmp_path) -> None:
    """Batches must reach admission together; only execution stays serialized."""

    class BarrierGW(FakeGW):
        def __init__(self) -> None:
            super().__init__()
            self.admissions = 0
            self.both = asyncio.Event()
            self.serialized = False

        async def check_low_admission(self):
            self.admissions += 1
            if self.admissions >= 2:
                self.both.set()
            try:
                await asyncio.wait_for(self.both.wait(), timeout=0.5)
            except TimeoutError:
                self.serialized = True
            return True, 0, "opportunistic"

    async def scenario() -> tuple[BarrierGW, BatchManager, list[str]]:
        gw = BarrierGW()
        manager = BatchManager(tmp_path / "batch", gw, FakeCfg(),
                               lambda request: object(), lambda c, p, b: False)
        ids = []
        for i in range(2):
            line = {"custom_id": f"c{i}", "method": "POST", "url": "/v1/chat/completions",
                    "body": {"model": "m", "messages": [{"role": "user", "content": "x"}]}}
            fid = manager.create_file("in.jsonl", "batch",
                                      (json.dumps(line) + "\n").encode("utf-8"))["id"]
            bid = f"batch_gate_{i}"
            manager._save_batch(bid, batch_meta(bid, fid, 1))
            ids.append(bid)
        await asyncio.gather(*(manager._run(bid) for bid in ids))
        return gw, manager, ids

    gw, manager, ids = asyncio.run(scenario())
    assert not gw.serialized
    assert gw.admissions >= 2
    for bid in ids:
        meta = manager._load_batch(bid)
        assert meta is not None
        assert meta["status"] == "completed"
        assert meta["request_counts"] == {"total": 1, "completed": 1, "failed": 0}


# -- config wiring: [batch] adapter_result_timeout_s ------------------------ #

def test_adapter_result_timeout_knob_is_parsed(tmp_path) -> None:
    """[batch] adapter_result_timeout_s reaches Config, 24 h when absent."""
    from config import Config

    assert Config().batch_adapter_result_timeout_s == float(24 * 3600)

    empty = tmp_path / "empty.toml"
    empty.write_text("", encoding="utf-8")
    assert Config.load(str(empty)).batch_adapter_result_timeout_s == float(24 * 3600)

    path = tmp_path / "c.toml"
    path.write_text("[batch]\nadapter_result_timeout_s = 120.0\n", encoding="utf-8")
    cfg = Config.load(str(path))
    assert cfg.batch_adapter_result_timeout_s == 120.0
    manager = BatchManager(tmp_path / "batch", FakeGW(), cfg,
                           lambda request: object(), lambda c, p, b: False)
    assert manager.group_timeout_s == 120.0
