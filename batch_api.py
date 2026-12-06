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
import os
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
        self.max_group = int(getattr(cfg, "batch_adapter_max_group", 16))
        # Deux bornes imbriquees, toutes deux configurables :
        #  - adapter_timeout_s ([batch] adapter_timeout_s) borne l'attente du lot
        #    porte par l'adaptateur et rend un 502 diagnostique ;
        #  - group_timeout_s ([batch] adapter_result_timeout_s) borne la requete
        #    cliente elle-meme, plus large (24 h : le lot peut attendre la
        #    fenetre hors pointe).
        self.adapter_timeout_s = float(getattr(cfg, "batch_adapter_timeout_s", 1800.0))
        self.group_timeout_s = float(getattr(cfg, "batch_adapter_result_timeout_s", 24 * 3600.0))
        self.pending: list[tuple[dict[str, Any], asyncio.Future[Any]]] = []
        self._pending_lock = asyncio.Lock()
        # _flush_task ne porte que la temporisation wait_s : une tache de flush
        # n'y est jamais stockee, donc on ne peut pas annuler un flush qui a
        # deja extrait son groupe.
        self._flush_task: asyncio.Task[None] | None = None
        self._flushes: set[asyncio.Task[None]] = set()
        # Un seul lot rejoue a la fois. Pas de Ticket du planificateur : son
        # park_timeout (120 s) faisait echouer les lots par salve des qu'un
        # client interactif tenait les slots, au lieu d'attendre la fenetre low.
        self._run_lock = asyncio.Lock()

    def _on_done(self, batch_id: str, task: asyncio.Task[None]) -> None:
        self.tasks.pop(batch_id, None)
        # Toute tache terminee libere son event : un waiter (adaptateur,
        # annulation) ne doit pas patienter sur un event que plus personne ne
        # signalera. L'event sort du dict pour ne pas fuir a chaque lot.
        ev = self._done_events.pop(batch_id, None)
        if ev is not None:
            ev.set()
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
        # Nom unique par ecriture : deux sauvegardes concurrentes du meme lot
        # (worker + annulation) ne doivent pas se partager un .tmp fixe.
        tmp = p.with_suffix(f".{uuid.uuid4().hex}.tmp")
        tmp.write_text(json.dumps(meta), encoding="utf-8")
        # Windows refuse de remplacer une cible ouverte en lecture : un poll
        # HTTP peut lire le .json pendant que le worker le reecrit. On retente
        # au lieu de laisser le worker mourir sur un acces transitoire.
        for attempt in range(5):
            try:
                tmp.replace(p)
                return
            except PermissionError:
                if attempt == 4:
                    with contextlib.suppress(OSError):
                        tmp.unlink()
                    raise
                time.sleep(0.005)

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
            if item.get("method", "POST") != "POST":
                raise ValueError(f"line {i}: method must be 'POST'")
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

    @staticmethod
    def _parse_line(line: str, index: int) -> tuple[dict[str, Any] | None, tuple[str, str] | None]:
        """Parse one input line into (item, None) or (None, (custom_id, message))."""
        fallback = f"line_{index:04d}"
        try:
            item = json.loads(line)
        except ValueError as exc:
            return None, (fallback, f"invalid JSON: {exc}")
        if not isinstance(item, dict):
            return None, (fallback, "line is not a JSON object")
        custom_id = item.get("custom_id")
        if not isinstance(custom_id, str) or not custom_id:
            return None, (fallback, "missing custom_id")
        if not isinstance(item.get("body"), dict):
            return None, (custom_id, "body must be an object")
        return item, None

    @staticmethod
    def _error_row(custom_id: str, status_code: int, message: str) -> dict[str, Any]:
        return {
            "id": "batch_req_" + uuid.uuid4().hex[:16],
            "custom_id": custom_id,
            "response": {
                "status_code": status_code,
                "request_id": "req_" + uuid.uuid4().hex[:16],
                "body": {"error": {"message": message}},
            },
            "error": {"message": message},
        }

    def _enter_active(self) -> bool:
        """Reserve one active_requests slot; pair it with _exit_active."""
        try:
            self.gw.active_requests = getattr(self.gw, "active_requests", 0) + 1
        except Exception:  # noqa: BLE001 - gateway without the counter: nothing to pair
            return False
        return True

    def _exit_active(self) -> None:
        # Pas de max(0, ...) : le clamp masquerait un desequilibre et pourrait
        # effacer l'increment d'une requete interactive concurrente.
        current = getattr(self.gw, "active_requests", 0)
        if current > 0:
            self.gw.active_requests = current - 1

    async def _replay_item(self, item: dict[str, Any], admitted: bool) -> dict[str, Any]:
        status_code = 500
        body: dict[str, Any] = {"error": {"message": "batch deadline exceeded"}}
        if admitted:
            if not await self.gw.ensure_ready():
                body = {"error": {"message": "backend unavailable"}}
            else:
                leased = self._enter_active()
                try:
                    status_code, body = await self._execute_one(item)
                except Exception as exc:
                    await self.gw.note_backend_error(exc, "batch")
                    status_code = 502
                    body = {"error": {"message": str(exc)[:500]}}
                finally:
                    if leased:
                        self._exit_active()
                    self.gw.note_request("low")
                    self.gw.last_low_request = time.monotonic()
        return {
            "id": "batch_req_" + uuid.uuid4().hex[:16],
            "custom_id": item["custom_id"],
            "response": {
                "status_code": status_code,
                "request_id": "req_" + uuid.uuid4().hex[:16],
                "body": body,
            },
            "error": None if status_code == 200 else body.get("error"),
        }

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

            malformed = False
            fh = out.open("a", encoding="utf-8")
            try:
                for index, line in enumerate(lines):
                    latest = self._load_batch(batch_id)
                    if latest is not None and latest.get("status") == "cancelled":
                        return
                    item, parse_error = self._parse_line(line, index)
                    if item is None:
                        # Une ligne invalide ne doit pas tuer le worker : le lot
                        # resterait `in_progress` et serait relance a chaque
                        # demarrage. On ecrit une ligne d'echec pour ce
                        # custom_id et on marque le lot `failed` en sortie.
                        custom_id, message = parse_error
                        row = self._error_row(custom_id, 400, message)
                        fh.write(json.dumps(row, ensure_ascii=False) + "\n")
                        fh.flush()
                        done_ids.add(custom_id)
                        failed += 1
                        malformed = True
                        meta["request_counts"] = {"total": len(lines), "completed": completed, "failed": failed}
                        self._save_batch(batch_id, meta)
                        continue
                    custom_id = item["custom_id"]
                    if custom_id in done_ids:
                        continue
                    # L'admission se fait hors verrou : sinon un lot qui attend
                    # la fenetre hors pointe bloque l'entree des autres lots
                    # dans cette meme fenetre. Seule l'execution upstream reste
                    # serialisee, ce qui garde active_requests a 1.
                    admitted = await self._admitted(deadline)
                    async with self._run_lock:
                        row = await self._replay_item(item, admitted)
                    fh.write(json.dumps(row, ensure_ascii=False) + "\n")
                    fh.flush()
                    done_ids.add(custom_id)
                    if row["response"]["status_code"] == 200:
                        completed += 1
                    else:
                        failed += 1
                    meta["request_counts"] = {"total": len(lines), "completed": completed, "failed": failed}
                    self._save_batch(batch_id, meta)
                # fsync avant de declarer le lot termine : un redemarrage juste
                # apres ne doit pas perdre des lignes deja comptees.
                fh.flush()
                os.fsync(fh.fileno())
            finally:
                fh.close()
            meta["status"] = "failed" if malformed else "completed"
            meta["completed_at"] = int(time.time())
            meta["request_counts"] = {"total": len(lines), "completed": completed, "failed": failed}
            self._save_batch(batch_id, meta)
            LOG.info("batch %s %s: %s", batch_id, meta["status"], meta["request_counts"])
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
            if len(self.pending) >= self.max_group:
                # Le groupe est extrait ici, sous le verrou de la file, puis
                # remis a une tache dediee : on n'annule donc jamais un flush
                # qui a deja pris ses requetes.
                group = self.pending[:self.max_group]
                self.pending = self.pending[self.max_group:]
                self._cancel_delay()
                self._start_flush(group)
            elif self._flush_task is None or self._flush_task.done():
                self._flush_task = asyncio.create_task(self._flush_after_delay())
        try:
            # Sans borne, une future orpheline bloquait la requete cliente
            # indefiniment (worker annule, lot perdu).
            return await asyncio.wait_for(fut, timeout=self.group_timeout_s)
        except TimeoutError:
            if not fut.done():
                fut.cancel()
            return 502, {"error": {"message": "batch adapter timeout"}}, {}
        finally:
            if not fut.done():
                fut.cancel()

    def _cancel_delay(self) -> None:
        """Cancel the pending wait_s timer; never a flush that took its group."""
        task = self._flush_task
        if task is not None and not task.done():
            task.cancel()
        self._flush_task = None

    def _start_flush(self, group: list[tuple[dict[str, Any], asyncio.Future[Any]]]) -> None:
        task = asyncio.create_task(self._flush_group(group))
        self._flushes.add(task)
        task.add_done_callback(lambda t, g=group: self._flush_finished(t, g))

    def _flush_finished(
        self, task: asyncio.Task[None], group: list[tuple[dict[str, Any], asyncio.Future[Any]]]
    ) -> None:
        self._flushes.discard(task)
        if task.cancelled():
            # Tache annulee avant sa premiere execution : son `finally` n'a
            # jamais tourne, les futures du groupe sont encore ouvertes.
            self._fail_group(group, "batch adapter cancelled")

    async def _flush_after_delay(self) -> None:
        try:
            await asyncio.sleep(self.wait_s)
        except asyncio.CancelledError:
            return
        await self._flush_group()

    @staticmethod
    def _fail_group(
        group: list[tuple[dict[str, Any], asyncio.Future[Any]]], message: str
    ) -> None:
        for _body, fut in group:
            if not fut.done():
                fut.set_result((502, {"error": {"message": message}}, {}))

    async def _flush_group(
        self, group: list[tuple[dict[str, Any], asyncio.Future[Any]]] | None = None
    ) -> None:
        if group is None:
            async with self._pending_lock:
                if not self.pending:
                    return
                group = self.pending[:self.max_group]
                self.pending = self.pending[self.max_group:]
                if self.pending and (self._flush_task is None or self._flush_task.done()):
                    self._flush_task = asyncio.create_task(self._flush_after_delay())
        try:
            await self._dispatch_group(group)
        except asyncio.CancelledError:
            # `except Exception` ne voit pas CancelledError (BaseException depuis
            # 3.8) : sans ce chemin, les futures du groupe restaient non
            # resolues et les requetes clientes bloquees.
            self._fail_group(group, "batch adapter cancelled")
            raise
        except Exception as exc:
            LOG.warning("batch adapter group failed: %s", exc)
            self._fail_group(group, str(exc)[:300])
        finally:
            # Toute future du groupe finit resolue, quel que soit le chemin de
            # sortie : _fail_group ne touche que les futures encore ouvertes.
            self._fail_group(group, "batch adapter ended without a result")

    async def _dispatch_group(
        self, group: list[tuple[dict[str, Any], asyncio.Future[Any]]]
    ) -> None:
        # Un corps non-objet est rejete ici : sinon `.get("model")` levait un
        # AttributeError hors du try et le groupe restait sans reponse.
        resolved: list[tuple[int, dict[str, Any]]] = []
        for index, (body, fut) in enumerate(group):
            if not isinstance(body, dict):
                if not fut.done():
                    fut.set_result((400, {"error": {"message": "body must be an object"}}, {}))
                continue
            resolved.append((index, body))
        if not resolved:
            return
        # Group requests by model so llama-swap does not reload between items.
        ordered = sorted(resolved, key=lambda pair: str(pair[1].get("model") or ""))
        lines = [
            json.dumps(
                {
                    "custom_id": f"adapter_{index}",
                    "method": "POST",
                    "url": "/v1/chat/completions",
                    "body": body,
                },
                ensure_ascii=False,
            )
            for index, body in ordered
        ]
        fmeta = self.create_file("adapter.jsonl", "batch", ("\n".join(lines) + "\n").encode("utf-8"))
        bmeta = self.create_batch(fmeta["id"], "/v1/chat/completions", "24h")
        ev = self._done_events.setdefault(bmeta["id"], asyncio.Event())
        try:
            # Borne interne configurable ([batch] adapter_timeout_s, 1800 s par
            # defaut). 300 s etait faux : un lot peut attendre la fenetre hors
            # pointe jusqu'a BATCH_WINDOW_S sous _run_lock. La borne reste finie
            # et rend un 502 diagnostique au lieu de bloquer le client ; la
            # requete cliente garde sa propre borne, plus large
            # ([batch] adapter_result_timeout_s, voir chat_via_batch).
            await asyncio.wait_for(ev.wait(), timeout=self.adapter_timeout_s)
        except TimeoutError:
            self.cancel_batch(bmeta["id"])
            LOG.warning(
                "batch %s: adapter timed out after %ss", bmeta["id"], self.adapter_timeout_s
            )
            raise RuntimeError(
                f"batch adapter timeout after {self.adapter_timeout_s:g}s "
                f"(batch {bmeta['id']})"
            ) from None
        except asyncio.CancelledError:
            self.cancel_batch(bmeta["id"])
            raise
        meta = self._load_batch(bmeta["id"]) or bmeta
        if meta["status"] != "completed" or not meta.get("output_file_id"):
            raise RuntimeError(f"batch failed: {meta['status']}")
        rows: dict[str, dict[str, Any]] = {}
        for line in self._file_path(meta["output_file_id"]).read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            row = json.loads(line)
            rows[row["custom_id"]] = row
        for index, _body in resolved:
            fut = group[index][1]
            if fut.done():
                continue
            row = rows.get(f"adapter_{index}")
            if row is None:
                fut.set_result((502, {"error": {"message": "missing batch result"}}, {}))
                continue
            resp = row.get("response", {})
            fut.set_result((resp.get("status_code", 500), resp.get("body", {}), {}))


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
