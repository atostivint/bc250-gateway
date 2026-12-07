"""On-disk batch state: files, batch metadata, retention and lifecycle."""
from __future__ import annotations

import contextlib
import json
import logging
import re
import time
import uuid
from pathlib import Path
from typing import Any

LOG = logging.getLogger("bc250-gateway.batch")

MAX_BATCH_REQUESTS = 512
RETENTION_S = 7 * 86400
_SAFE_ID_RE = re.compile(r"^[A-Za-z0-9_-]+$")


class BatchStoreMixin:
    """JSONL files and batch metadata persisted under the state directory."""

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
