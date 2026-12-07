"""Batch worker: replay each input line through the gateway's low window."""
from __future__ import annotations

import asyncio
import json
import logging
import os
import time
import uuid
from typing import Any

LOG = logging.getLogger("bc250-gateway.batch")

BATCH_WINDOW_S = 24 * 3600


class BatchWorkerMixin:
    """Resumes, replays and finalizes a batch; one upstream call at a time."""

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


    def _spawn_batch(self, batch_id: str) -> None:
        self._done_events.setdefault(batch_id, asyncio.Event())
        task = asyncio.create_task(self._run(batch_id))
        self.tasks[batch_id] = task
        task.add_done_callback(lambda t, bid=batch_id: self._on_done(bid, t))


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


def httpx_timeout() -> Any:
    # imported lazily so tests can run without an installed httpx in the path
    import httpx
    return httpx.Timeout(600.0, connect=10.0)
