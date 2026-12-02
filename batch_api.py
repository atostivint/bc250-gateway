"""OpenAI-compatible Files + Batches API for the BC-250 gateway.

The gateway already owns wake/sleep, the low-priority admission queue and the
single upstream llama.cpp endpoint. This module adds the two endpoints the
OpenAI SDK uses for Batch API work:

    POST /v1/files                (multipart: file + purpose=batch)
    GET  /v1/files/{id}/content
    POST /v1/batches              (input_file_id, endpoint, completion_window)
    GET  /v1/batches/{id}

A batch is a JSONL file of OpenAI batch request lines. Each line is replayed
through the SAME admission path as a live low-priority request (off-peak
window, wake, scheduler slot), sequentially, and the reply is written to an
output JSONL file in the standard Batch API shape. State lives on the gateway
PVC so a pod restart does not lose a running batch.

No credential is ever stored here: authentication is delegated to the gateway.
"""
from __future__ import annotations

import asyncio
import json
import logging
import time
import uuid
from collections.abc import Callable
from pathlib import Path
from typing import Any

from fastapi import FastAPI, File, Form, Request, UploadFile
from fastapi.responses import JSONResponse, Response

LOG = logging.getLogger("bc250-gateway.batch")

MAX_BATCH_REQUESTS = 512
BATCH_WINDOW_S = 24 * 3600


class BatchManager:
    def __init__(
        self,
        state_dir: Path,
        gw: Any,
        cfg: Any,
        auth_fn: Callable[[Request], Any],
        reasoning_fn: Callable[[Any, str, Any], bool],
    ) -> None:
        self.dir = state_dir
        self.dir.mkdir(parents=True, exist_ok=True)
        (self.dir / "files").mkdir(exist_ok=True)
        (self.dir / "batches").mkdir(exist_ok=True)
        self.gw = gw
        self.cfg = cfg
        self.auth_fn = auth_fn
        self.reasoning_fn = reasoning_fn
        self.tasks: set[asyncio.Task] = set()
        # Transparent adapter: groups individual /batch/v1/chat/completions
        # calls into one gateway batch. Kept small and short-lived.
        self.wait_s = float(getattr(cfg, "batch_adapter_wait_s", 0.5))
        self.max_group = int(getattr(cfg, "batch_adapter_max_group", 16))
        self.pending: list[tuple[dict[str, Any], asyncio.Future]] = []
        self._pending_lock = asyncio.Lock()
        # Un seul lot rejoue a la fois. Pas de Ticket du planificateur : son
        # park_timeout (120 s) faisait echouer les lots par salve des qu'un
        # client interactif tenait les slots, au lieu d'attendre la fenetre low.
        self._run_lock = asyncio.Lock()

    def _on_done(self, task: asyncio.Task) -> None:
        self.tasks.discard(task)
        if task.cancelled():
            return
        exc = task.exception()
        if exc is not None:
            LOG.error("batch worker failed: %s", exc)

    # -- persistence -------------------------------------------------------- #
    def _file_path(self, file_id: str) -> Path:
        return self.dir / "files" / f"{file_id}.jsonl"

    def _batch_path(self, batch_id: str) -> Path:
        return self.dir / "batches" / f"{batch_id}.json"

    def _save_batch(self, batch_id: str, meta: dict[str, Any]) -> None:
        p = self._batch_path(batch_id)
        tmp = p.with_suffix(".tmp")
        tmp.write_text(json.dumps(meta))
        tmp.replace(p)

    def _load_batch(self, batch_id: str) -> dict[str, Any] | None:
        try:
            return json.loads(self._batch_path(batch_id).read_text())
        except Exception:
            return None

    async def start(self) -> None:
        """Resume unfinished batches from the running event loop."""
        for p in (self.dir / "batches").glob("*.json"):
            try:
                meta = json.loads(p.read_text())
            except Exception:
                continue
            if meta.get("status") in {"validating", "in_progress"}:
                LOG.info("resuming batch %s after restart", meta["id"])
                task = asyncio.create_task(self._run(meta["id"]))
                self.tasks.add(task)
                task.add_done_callback(self._on_done)

    # -- public helpers ----------------------------------------------------- #
    def create_file(self, filename: str, purpose: str, content: bytes) -> dict[str, Any]:
        if purpose != "batch":
            raise ValueError("purpose must be 'batch'")
        lines = [line for line in content.decode("utf-8").splitlines() if line.strip()]
        parsed = [json.loads(line) for line in lines]
        if not parsed:
            raise ValueError("empty batch file")
        if len(parsed) > MAX_BATCH_REQUESTS:
            raise ValueError(f"too many requests: {len(parsed)} > {MAX_BATCH_REQUESTS}")
        for i, item in enumerate(parsed):
            if not isinstance(item, dict) or not item.get("custom_id"):
                raise ValueError(f"line {i}: missing custom_id")
            if item.get("url") != "/v1/chat/completions":
                raise ValueError(f"line {i}: unsupported url {item.get('url')!r}")
            if not isinstance(item.get("body"), dict):
                raise ValueError(f"line {i}: body must be an object")
        file_id = "file_" + uuid.uuid4().hex[:24]
        self._file_path(file_id).write_text("\n".join(lines) + "\n")
        return {
            "id": file_id,
            "object": "file",
            "bytes": len(content),
            "created_at": int(time.time()),
            "filename": filename or "batch_input.jsonl",
            "purpose": purpose,
            "status": "uploaded",
        }

    def create_batch(self, input_file_id: str, endpoint: str, completion_window: str) -> dict[str, Any]:
        if endpoint != "/v1/chat/completions":
            raise ValueError(f"unsupported endpoint {endpoint!r}")
        if completion_window != "24h":
            raise ValueError(f"unsupported completion_window {completion_window!r}")
        path = self._file_path(input_file_id)
        if not path.exists():
            raise ValueError(f"unknown input file {input_file_id}")
        total = len([line for line in path.read_text().splitlines() if line.strip()])
        batch_id = "batch_" + uuid.uuid4().hex[:24]
        now = int(time.time())
        meta: dict[str, Any] = {
            "id": batch_id,
            "object": "batch",
            "status": "in_progress",
            "endpoint": endpoint,
            "completion_window": completion_window,
            "input_file_id": input_file_id,
            "output_file_id": None,
            "error_file_id": None,
            "created_at": now,
            "in_progress_at": now,
            "completed_at": None,
            "request_counts": {"total": total, "completed": 0, "failed": 0},
            "submitted_by": {"type": "api_key"},
        }
        self._save_batch(batch_id, meta)
        task = asyncio.create_task(self._run(batch_id))
        self.tasks.add(task)
        task.add_done_callback(self._on_done)
        return meta

    # -- worker ------------------------------------------------------------- #
    async def _admitted(self, deadline: float) -> bool:
        """Wait for the gateway's low-priority window; never bypass it."""
        while time.monotonic() < deadline:
            allowed, retry_s, _reason = await self.gw.check_low_admission()
            if allowed:
                return True
            await asyncio.sleep(min(max(1, retry_s), 60))
        return False

    async def _execute_one(self, item: dict[str, Any]) -> tuple[int, dict[str, Any]]:
        body = json.loads(json.dumps(item["body"]))
        self.reasoning_fn(self.cfg, item["url"], body)
        payload = json.dumps(body, ensure_ascii=False, separators=(",", ":")).encode()
        headers = {"Content-Type": "application/json", "Connection": "close"}
        r = await self.gw._client.post(
            self.cfg.backend_url + item["url"], headers=headers, content=payload,
            timeout=httpx_timeout(),
        )
        try:
            parsed = r.json()
        except Exception:
            parsed = {"error": {"message": r.text[:500]}}
        return r.status_code, parsed

    async def _run(self, batch_id: str) -> None:
        meta = self._load_batch(batch_id)
        if meta is None:
            return
        deadline = meta["created_at"] + BATCH_WINDOW_S - time.time() + time.monotonic()
        try:
            lines = [line for line in self._file_path(meta["input_file_id"]).read_text().splitlines() if line.strip()]
        except Exception as exc:
            LOG.error("batch %s: cannot read input: %s", batch_id, exc)
            meta["status"] = "failed"
            self._save_batch(batch_id, meta)
            return

        out_id = "file_batchout_" + uuid.uuid4().hex[:24]
        out = self._file_path(out_id)
        async with self._run_lock:
            with out.open("w") as fh:
                for line in lines:
                    item = json.loads(line)
                    custom_id = item["custom_id"]
                    status_code = 500
                    body: dict[str, Any] = {"error": {"message": "batch deadline exceeded"}}
                    # L'admission low decide du moment (opportuniste si la carte est
                    # eveillee, sinon fenetre 22h-06h). Ensuite on attend le tour
                    # du lot, sans limite de 120 s et sans voler les slots high.
                    if await self._admitted(deadline):
                        if not await self.gw.ensure_ready():
                            body = {"error": {"message": "backend unavailable"}}
                        else:
                            try:
                                status_code, body = await self._execute_one(item)
                            except Exception as exc:
                                await self.gw.note_backend_error(exc, "batch")
                                status_code = 502
                                body = {"error": {"message": str(exc)[:500]}}
                            finally:
                                self.gw.note_request("low")
                                self.gw.last_low_request = time.monotonic()
                    row = {
                        "id": "batch_req_" + uuid.uuid4().hex[:16],
                        "custom_id": custom_id,
                        "response": {
                            "status_code": status_code,
                            "request_id": "req_" + uuid.uuid4().hex[:16],
                            "body": body,
                        },
                        "error": None if status_code == 200 else body.get("error"),
                    }
                    fh.write(json.dumps(row, ensure_ascii=False) + "\n")
                    fh.flush()
                    counts = meta["request_counts"]
                    counts["completed" if status_code == 200 else "failed"] += 1
                    self._save_batch(batch_id, meta)
        meta["status"] = "completed"
        meta["output_file_id"] = out_id
        meta["completed_at"] = int(time.time())
        self._save_batch(batch_id, meta)
        LOG.info("batch %s completed: %s", batch_id, meta["request_counts"])


    async def chat_via_batch(self, body: dict[str, Any]) -> tuple[int, dict[str, Any], dict[str, str]]:
        """Queue one chat request and return its individual response."""
        loop = asyncio.get_running_loop()
        fut: asyncio.Future = loop.create_future()
        async with self._pending_lock:
            self.pending.append((body, fut))
            should_flush = len(self.pending) >= self.max_group
        if should_flush:
            asyncio.create_task(self._flush_group())
        else:
            asyncio.create_task(self._flush_after_delay())
        status, payload, headers = await fut
        return status, payload, headers

    async def _flush_after_delay(self) -> None:
        await asyncio.sleep(self.wait_s)
        await self._flush_group()

    async def _flush_group(self) -> None:
        async with self._pending_lock:
            if not self.pending:
                return
            group = self.pending[:self.max_group]
            self.pending = self.pending[self.max_group:]
        lines = []
        for i, (body, _fut) in enumerate(group):
            lines.append(json.dumps({"custom_id": f"adapter_{i}", "method": "POST",
                                     "url": "/v1/chat/completions", "body": body},
                                    ensure_ascii=False))
        try:
            fmeta = self.create_file("adapter.jsonl", "batch", ("\n".join(lines) + "\n").encode())
            bmeta = self.create_batch(fmeta["id"], "/v1/chat/completions", "24h")
            deadline = time.monotonic() + 300
            while True:
                meta = self._load_batch(bmeta["id"]) or bmeta
                if meta["status"] in ("completed", "failed"):
                    break
                if time.monotonic() > deadline:
                    raise TimeoutError("batch adapter deadline")
                await asyncio.sleep(0.2)
            if meta["status"] != "completed" or not meta.get("output_file_id"):
                raise RuntimeError(f"batch failed: {meta['status']}")
            rows = {}
            for line in self._file_path(meta["output_file_id"]).read_text().splitlines():
                if not line.strip():
                    continue
                row = json.loads(line)
                rows[row["custom_id"]] = row
            for i, (_body, fut) in enumerate(group):
                row = rows.get(f"adapter_{i}")
                if row is None:
                    fut.set_result((502, {"error": {"message": "missing batch result"}}, {}))
                    continue
                resp = row.get("response", {})
                fut.set_result((resp.get("status_code", 500), resp.get("body", {}), {}))
        except Exception as exc:
            for _body, fut in group:
                if not fut.done():
                    fut.set_result((502, {"error": {"message": str(exc)[:300]}}, {}))


def httpx_timeout() -> Any:
    # imported lazily so tests can run without an installed httpx in the path
    import httpx
    return httpx.Timeout(600.0, connect=10.0)


def install(app: FastAPI, manager: BatchManager) -> None:
    @app.post("/v1/files")
    async def upload(
        request: Request,
        file: UploadFile = File(...),
        purpose: str = Form("batch"),
    ) -> Response:
        if manager.auth_fn(request) is None:
            return JSONResponse({"error": "unauthorized"}, status_code=401)
        try:
            meta = manager.create_file(file.filename or "batch_input.jsonl", purpose, await file.read())
        except Exception as exc:
            return JSONResponse({"error": {"message": str(exc), "type": "invalid_request_error"}},
                                status_code=400)
        return JSONResponse(meta)

    @app.post("/batch/v1/chat/completions")
    async def batched_chat(request: Request) -> Response:
        if manager.auth_fn(request) is None:
            return JSONResponse({"error": "unauthorized"}, status_code=401)
        allowed, retry_s, _reason = await manager.gw.check_low_admission()
        if not allowed:
            return JSONResponse({"error": {"message": "low-priority deferred",
                                           "type": "off_peak_deferred",
                                           "retry_after_s": retry_s}},
                                status_code=503, headers={"retry-after": str(retry_s)})
        try:
            body = await request.json()
        except Exception as exc:
            return JSONResponse({"error": {"message": str(exc)}}, status_code=400)
        status, payload, headers = await manager.chat_via_batch(body)
        return JSONResponse(payload, status_code=status, headers=headers)

    @app.get("/v1/files/{file_id}")
    async def get_file(file_id: str, request: Request) -> Response:
        if manager.auth_fn(request) is None:
            return JSONResponse({"error": "unauthorized"}, status_code=401)
        try:
            stat = manager._file_path(file_id).stat()
        except OSError:
            return JSONResponse({"error": {"message": "file not found"}}, status_code=404)
        return JSONResponse({"id": file_id, "object": "file", "bytes": stat.st_size,
                             "created_at": int(stat.st_mtime), "filename": file_id,
                             "purpose": "batch", "status": "processed"})

    @app.get("/v1/files/{file_id}/content")
    async def file_content(file_id: str, request: Request) -> Response:
        if manager.auth_fn(request) is None:
            return JSONResponse({"error": "unauthorized"}, status_code=401)
        try:
            data = manager._file_path(file_id).read_bytes()
        except OSError:
            return JSONResponse({"error": {"message": "file not found"}}, status_code=404)
        return Response(data, media_type="application/octet-stream")

    @app.post("/v1/batches")
    async def create_batch(request: Request) -> Response:
        if manager.auth_fn(request) is None:
            return JSONResponse({"error": "unauthorized"}, status_code=401)
        try:
            payload = await request.json()
            meta = manager.create_batch(
                str(payload["input_file_id"]),
                str(payload.get("endpoint", "/v1/chat/completions")),
                str(payload.get("completion_window", "24h")),
            )
        except Exception as exc:
            return JSONResponse({"error": {"message": str(exc), "type": "invalid_request_error"}},
                                status_code=400)
        return JSONResponse(meta)

    @app.get("/v1/batches/{batch_id}")
    async def get_batch(batch_id: str, request: Request) -> Response:
        if manager.auth_fn(request) is None:
            return JSONResponse({"error": "unauthorized"}, status_code=401)
        meta = manager._load_batch(batch_id)
        if meta is None:
            return JSONResponse({"error": {"message": "batch not found"}}, status_code=404)
        return JSONResponse(meta)
