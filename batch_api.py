"""OpenAI-compatible Files + Batches API for the BC-250 gateway.

The gateway already owns wake/sleep, the low-priority admission queue and the
single upstream llama.cpp endpoint. This module adds the endpoints the
OpenAI SDK uses for Batch API work:

    POST /v1/files                (multipart: file + purpose=batch)
    GET  /v1/files/{id}
    GET  /v1/files/{id}/content
    POST /v1/batches              (input_file_id, endpoint, completion_window)
    GET  /v1/batches
    GET  /v1/batches/{id}
    POST /v1/batches/{id}/cancel

A batch is a JSONL file of OpenAI batch request lines. Each line is replayed
through the gateway's low-priority admission window. In-flight lines are bounded
per model by a BatchManager-wide semaphore sized
`min(sched.model_cap(model), queue.low_slots)` (default `1` for an undeclared
model), shared across all concurrent batches so neither resumed batches nor the
API/adapter can exceed the backend's parallelism. Replies are written atomically
to an output JSONL file in the standard Batch API shape. State lives on the
gateway PVC so a pod restart does not lose a running batch.

No credential is ever stored here: authentication is delegated to the gateway.
"""

from __future__ import annotations

import asyncio  # noqa: F401 - re-export: callers (tests) patch batch_api.asyncio
import logging

from fastapi import FastAPI, File, Form, Request, UploadFile
from fastapi.responses import JSONResponse, Response

from batch import BatchManager
from batch.store import _SAFE_ID_RE, MAX_BATCH_REQUESTS, RETENTION_S
from batch.worker import BATCH_WINDOW_S, httpx_timeout
from maintenance import deferred_payload, deferred_response

LOG = logging.getLogger("bc250-gateway.batch")

__all__ = [
    "BATCH_WINDOW_S",
    "LOG",
    "MAX_BATCH_REQUESTS",
    "RETENTION_S",
    "_SAFE_ID_RE",
    "BatchManager",
    "httpx_timeout",
    "install",
]


def _maintenance_defer(manager: BatchManager) -> Response | None:
    """Defer every batch endpoint through the same flag as low-priority chat."""
    gw = manager.gw
    state = getattr(gw, "maintenance", None)
    if state is None:  # BatchManager also runs against minimal gw fakes.
        return None
    expire = getattr(gw, "maybe_expire_maintenance", None)
    if expire is not None:
        expire()
    if not state.enabled:
        return None
    retry_s = state.remaining_s()
    state.deferred_rejects += 1
    if hasattr(gw, "maintenance_deferred_rejects"):
        gw.maintenance_deferred_rejects += 1
    return deferred_response(retry_s)


def install(app: FastAPI, manager: BatchManager) -> None:
    @app.post("/v1/files")
    async def upload(
        request: Request,
        file: UploadFile = File(...),
        purpose: str = Form("batch"),
    ) -> Response:
        if manager.auth_fn(request) is None:
            return JSONResponse({"error": "unauthorized"}, status_code=401)
        deferred = _maintenance_defer(manager)
        if deferred is not None:
            return deferred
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
        deferred = _maintenance_defer(manager)
        if deferred is not None:
            return deferred
        allowed, retry_s, reason = await manager.gw.check_low_admission()
        if not allowed:
            # Miroir de proxy.py : un refus d'admission low se compte, sinon
            # /admin/status et /metrics sous-estiment les rejets du chemin batch.
            manager.gw.low_deferred_rejects = getattr(manager.gw, "low_deferred_rejects", 0) + 1
            return JSONResponse(deferred_payload(retry_s, reason),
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
        deferred = _maintenance_defer(manager)
        if deferred is not None:
            return deferred
        try:
            stat = manager._file_path(file_id).stat()
        except ValueError:
            return JSONResponse({"error": {"message": "invalid file id"}}, status_code=400)
        except OSError:
            return JSONResponse({"error": {"message": "file not found"}}, status_code=404)
        return JSONResponse({"id": file_id, "object": "file", "bytes": stat.st_size,
                             "created_at": int(stat.st_mtime), "filename": file_id,
                             "purpose": "batch", "status": "processed"})

    @app.get("/v1/files/{file_id}/content")
    async def file_content(file_id: str, request: Request) -> Response:
        if manager.auth_fn(request) is None:
            return JSONResponse({"error": "unauthorized"}, status_code=401)
        deferred = _maintenance_defer(manager)
        if deferred is not None:
            return deferred
        try:
            data = manager._file_path(file_id).read_bytes()
        except ValueError:
            return JSONResponse({"error": {"message": "invalid file id"}}, status_code=400)
        except OSError:
            return JSONResponse({"error": {"message": "file not found"}}, status_code=404)
        return Response(data, media_type="application/octet-stream")

    @app.get("/v1/batches")
    async def list_batches(request: Request, limit: int = 20) -> Response:
        if manager.auth_fn(request) is None:
            return JSONResponse({"error": "unauthorized"}, status_code=401)
        deferred = _maintenance_defer(manager)
        if deferred is not None:
            return deferred
        data = manager.list_batches(limit=limit)
        return JSONResponse({"object": "list", "data": data})

    @app.post("/v1/batches")
    async def create_batch(request: Request) -> Response:
        if manager.auth_fn(request) is None:
            return JSONResponse({"error": "unauthorized"}, status_code=401)
        deferred = _maintenance_defer(manager)
        if deferred is not None:
            return deferred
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
        deferred = _maintenance_defer(manager)
        if deferred is not None:
            return deferred
        try:
            meta = manager._load_batch(batch_id)
        except ValueError:
            return JSONResponse({"error": {"message": "invalid batch id"}}, status_code=400)
        if meta is None:
            return JSONResponse({"error": {"message": "batch not found"}}, status_code=404)
        return JSONResponse(meta)

    @app.post("/v1/batches/{batch_id}/cancel")
    async def cancel_batch(batch_id: str, request: Request) -> Response:
        if manager.auth_fn(request) is None:
            return JSONResponse({"error": "unauthorized"}, status_code=401)
        deferred = _maintenance_defer(manager)
        if deferred is not None:
            return deferred
        try:
            meta = manager.cancel_batch(batch_id)
        except ValueError:
            return JSONResponse({"error": {"message": "invalid batch id"}}, status_code=400)
        if meta is None:
            return JSONResponse({"error": {"message": "batch not found"}}, status_code=404)
        return JSONResponse(meta)
