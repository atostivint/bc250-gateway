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
through the gateway's low-priority admission window, serialized by `_run_lock`
so bursts never race or hit the interactive scheduler timeout, and the reply is
written to an output JSONL file in the standard Batch API shape. State lives on
the gateway PVC so a pod restart does not lose a running batch.

No credential is ever stored here: authentication is delegated to the gateway.
"""
from __future__ import annotations

import asyncio
import contextlib
import json
import logging
import re
import time
import uuid
from collections.abc import Callable
from pathlib import Path
from typing import Any

from fastapi import FastAPI, File, Form, Request, UploadFile
from fastapi.responses import JSONResponse, Response

from maintenance import deferred_payload as deferred_payload, deferred_response as deferred_response

LOG = logging.getLogger("bc250-gateway.batch")

MAX_BATCH_REQUESTS = 512
BATCH_WINDOW_S = 24 * 3600
RETENTION_S = 7 * 86400
_SAFE_ID_RE = re.compile(r"^[A-Za-z0-9_-]+$")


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
        self.tasks: dict[str, asyncio.Task[None]] = {}
        self._done_events: dict[str, asyncio.Event] = {}
        # Transparent adapter: groups individual /batch/v1/chat/completions
        # calls into one gateway batch. Kept small and short-lived.
        self.wait_s = float(getattr(cfg, "batch_adapter_wait_s", 0.5))
        self.adapter_timeout_s = float(getattr(cfg, "batch_adapter_timeout_s", 1800.0))
        self.max_group = int(getattr(cfg, "batch_adapter_max_group", 16))
        self.pending: list[tuple[dict[str, Any], asyncio.Future[Any]]] = []
        self._pending_lock = asyncio.Lock()
        self._flush_task: asyncio.Task[None] | None = None
        # Un seul lot rejoue a la fois. Pas de Ticket du planificateur : son
        # park_timeout (120 s) faisait echouer les lots par salve des qu'un
        # client interactif tenait les slots, au lieu d'attendre la fenetre low.
        self._run_lock = asyncio.Lock()

    def _on_done(self, batch_id: str, task: asyncio.Task[None]) -> None:
        self.tasks.pop(batch_id, None)
        if task.cancelled():
            return
        exc = task.exception()
        if exc is not None:
            LOG.error("batch worker %s failed: %s", batch_id, exc)

    # -- persistence -------------------------------------------------------- #
    @staticmethod
    def _validate_id(value: str) -> str:
        if not value or not _SAFE_ID_RE.fullmatch(value):
            raise ValueError(f"invalid id {value!r}")
        return value

    def _file_path(self, file_id: str) -> Path:
        return self.dir / "files" / f"{self._validate_id(file_id)}.jsonl"

    def _batch_path(self, batch_id: str) -> Path:
        return self.dir / "batches" / f"{self._validate_id(batch_id)}.json"

    def _save_batch(self, batch_id: str, meta: dict[str, Any]) -> None:
        p = self._batch_path(batch_id)
        tmp = p.with_suffix(".tmp")
        tmp.write_text(json.dumps(meta), encoding="utf-8")
        tmp.replace(p)

    def _load_batch(self, batch_id: str) -> dict[str, Any] | None:
        try:
            return json.loads(self._batch_path(batch_id).read_text(encoding="utf-8"))
        except ValueError:
            raise
        except Exception:
            return None

    def _spawn_batch(self, batch_id: str) -> None:
        self._done_events.setdefault(batch_id, asyncio.Event())
        task = asyncio.create_task(self._run(batch_id))
        self.tasks[batch_id] = task
        task.add_done_callback(lambda t, bid=batch_id: self._on_done(bid, t))

    def prune_old(self, max_age_s: float = RETENTION_S, now: float | None = None) -> int:
        """Delete terminal batches and their files older than max_age_s."""
        cutoff = (time.time() if now is None else now) - max_age_s
        removed = 0
        for p in (self.dir / "batches").glob("*.json"):
            try:
                meta = json.loads(p.read_text(encoding="utf-8"))
            except Exception:
                continue
            if meta.get("status") not in {"completed", "failed", "cancelled"}:
                continue
            finished_at = meta.get("completed_at") or meta.get("cancelled_at") or meta.get("created_at") or 0
            if finished_at >= cutoff:
                continue
            for key in ("input_file_id", "output_file_id", "error_file_id"):
                fid = meta.get(key)
                if fid:
                    with contextlib.suppress(OSError, ValueError):
                        self._file_path(fid).unlink()
            with contextlib.suppress(OSError):
                p.unlink()
                removed += 1
        return removed

    async def start(self) -> None:
        """Prune old batches and resume unfinished batches from the running loop."""
        self.prune_old()
        for p in (self.dir / "batches").glob("*.json"):
            try:
                meta = json.loads(p.read_text(encoding="utf-8"))
            except Exception:
                continue
            if meta.get("status") in {"validating", "in_progress"}:
                LOG.info("resuming batch %s after restart", meta["id"])
                self._spawn_batch(meta["id"])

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
        self._file_path(file_id).write_text("\n".join(lines) + "\n", encoding="utf-8")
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
        total = len([line for line in path.read_text(encoding="utf-8").splitlines() if line.strip()])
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
        self._spawn_batch(batch_id)
        return meta

    def list_batches(self, limit: int = 20) -> list[dict[str, Any]]:
        items: list[dict[str, Any]] = []
        for p in (self.dir / "batches").glob("*.json"):
            try:
                items.append(json.loads(p.read_text(encoding="utf-8")))
            except Exception:
                continue
        items.sort(key=lambda m: m.get("created_at", 0), reverse=True)
        return items[: max(1, limit)]

    def cancel_batch(self, batch_id: str) -> dict[str, Any] | None:
        meta = self._load_batch(batch_id)
        if meta is None:
            return None
        if meta.get("status") not in {"completed", "failed", "cancelled"}:
            meta["status"] = "cancelled"
            meta["cancelled_at"] = int(time.time())
            self._save_batch(batch_id, meta)
            task = self.tasks.get(batch_id)
            if task is not None and not task.done():
                task.cancel()
            ev = self._done_events.get(batch_id)
            if ev is not None:
                ev.set()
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
        self.reasoning_fn(self.cfg, item["url"].lstrip("/"), body)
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
        ev = self._done_events.setdefault(batch_id, asyncio.Event())
        try:
            meta = self._load_batch(batch_id)
            if meta is None or meta.get("status") == "cancelled":
                return
            deadline = meta["created_at"] + BATCH_WINDOW_S - time.time() + time.monotonic()
            try:
                lines = [
                    line
                    for line in self._file_path(meta["input_file_id"]).read_text(encoding="utf-8").splitlines()
                    if line.strip()
                ]
            except Exception as exc:
                LOG.error("batch %s: cannot read input: %s", batch_id, exc)
                meta["status"] = "failed"
                meta["completed_at"] = int(time.time())
                self._save_batch(batch_id, meta)
                return

            out_id = meta.get("output_file_id") or ("file_batchout_" + uuid.uuid4().hex[:24])
            if meta.get("output_file_id") != out_id:
                meta["output_file_id"] = out_id
                self._save_batch(batch_id, meta)

            out = self._file_path(out_id)
            done_ids: set[str] = set()
            completed = 0
            failed = 0
            if out.exists():
                for existing in out.read_text(encoding="utf-8").splitlines():
                    if not existing.strip():
                        continue
                    try:
                        row = json.loads(existing)
                    except Exception:
                        continue
                    cid = row.get("custom_id")
                    if cid:
                        done_ids.add(cid)
                        if row.get("response", {}).get("status_code") == 200:
                            completed += 1
                        else:
                            failed += 1
                meta["request_counts"] = {"total": len(lines), "completed": completed, "failed": failed}
                self._save_batch(batch_id, meta)

            async with self._run_lock:
                with out.open("a", encoding="utf-8") as fh:
                    for line in lines:
                        latest = self._load_batch(batch_id)
                        if latest is not None and latest.get("status") == "cancelled":
                            return
                        item = json.loads(line)
                        custom_id = item["custom_id"]
                        if custom_id in done_ids:
                            continue
                        status_code = 500
                        body: dict[str, Any] = {"error": {"message": "batch deadline exceeded"}}
                        if await self._admitted(deadline):
                            if not await self.gw.ensure_ready():
                                body = {"error": {"message": "backend unavailable"}}
                            else:
                                self.gw.active_requests = getattr(self.gw, "active_requests", 0) + 1
                                try:
                                    status_code, body = await self._execute_one(item)
                                except Exception as exc:
                                    await self.gw.note_backend_error(exc, "batch")
                                    status_code = 502
                                    body = {"error": {"message": str(exc)[:500]}}
                                finally:
                                    self.gw.active_requests = max(
                                        0, getattr(self.gw, "active_requests", 1) - 1
                                    )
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
                        done_ids.add(custom_id)
                        if status_code == 200:
                            completed += 1
                        else:
                            failed += 1
                        meta["request_counts"] = {"total": len(lines), "completed": completed, "failed": failed}
                        self._save_batch(batch_id, meta)
            meta["status"] = "completed"
            meta["completed_at"] = int(time.time())
            self._save_batch(batch_id, meta)
            LOG.info("batch %s completed: %s", batch_id, meta["request_counts"])
        except asyncio.CancelledError:
            meta = self._load_batch(batch_id)
            if meta is not None and meta.get("status") not in {"completed", "failed", "cancelled"}:
                meta["status"] = "cancelled"
                meta["cancelled_at"] = int(time.time())
                self._save_batch(batch_id, meta)
            raise
        finally:
            ev.set()

    async def chat_via_batch(self, body: dict[str, Any]) -> tuple[int, dict[str, Any], dict[str, str]]:
        """Queue one chat request and return its individual response."""
        loop = asyncio.get_running_loop()
        fut: asyncio.Future[Any] = loop.create_future()
        async with self._pending_lock:
            self.pending.append((body, fut))
            should_flush = len(self.pending) >= self.max_group
            if should_flush:
                if self._flush_task is not None and not self._flush_task.done():
                    self._flush_task.cancel()
                    self._flush_task = None
                asyncio.create_task(self._flush_group())
            elif self._flush_task is None or self._flush_task.done():
                self._flush_task = asyncio.create_task(self._flush_after_delay())
        status, payload, headers = await fut
        return status, payload, headers

    async def _flush_after_delay(self) -> None:
        try:
            await asyncio.sleep(self.wait_s)
        except asyncio.CancelledError:
            return
        await self._flush_group()

    async def _flush_group(self) -> None:
        async with self._pending_lock:
            if not self.pending:
                return
            group = self.pending[:self.max_group]
            self.pending = self.pending[self.max_group:]
            if self.pending and (self._flush_task is None or self._flush_task.done()):
                self._flush_task = asyncio.create_task(self._flush_after_delay())
        # Group requests by model so llama-swap does not reload between items.
        ordered = sorted(
            enumerate(group),
            key=lambda pair: str(pair[1][0].get("model") or ""),
        )
        lines = [
            json.dumps(
                {
                    "custom_id": f"adapter_{orig_idx}",
                    "method": "POST",
                    "url": "/v1/chat/completions",
                    "body": body,
                },
                ensure_ascii=False,
            )
            for orig_idx, (body, _fut) in ordered
        ]
        batch_id = "unknown"
        try:
            fmeta = self.create_file("adapter.jsonl", "batch", ("\n".join(lines) + "\n").encode("utf-8"))
            bmeta = self.create_batch(fmeta["id"], "/v1/chat/completions", "24h")
            batch_id = bmeta["id"]
            ev = self._done_events.get(batch_id)
            if ev is not None:
                await asyncio.wait_for(ev.wait(), timeout=self.adapter_timeout_s)
            meta = self._load_batch(batch_id) or bmeta
            if meta["status"] != "completed" or not meta.get("output_file_id"):
                raise RuntimeError(f"batch failed: {meta['status']}")
            rows = {}
            for line in self._file_path(meta["output_file_id"]).read_text(encoding="utf-8").splitlines():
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
        except asyncio.TimeoutError:
            LOG.warning("batch %s: adapter timed out after %ss", batch_id, self.adapter_timeout_s)
            message = f"batch adapter timeout after {self.adapter_timeout_s:g}s (batch {batch_id})"
            for _body, fut in group:
                if not fut.done():
                    fut.set_result((502, {"error": {"message": message}}, {}))
        except Exception as exc:
            for _body, fut in group:
                if not fut.done():
                    fut.set_result((502, {"error": {"message": str(exc)[:300]}}, {}))


def httpx_timeout() -> Any:
    # imported lazily so tests can run without an installed httpx in the path
    import httpx
    return httpx.Timeout(600.0, connect=10.0)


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
