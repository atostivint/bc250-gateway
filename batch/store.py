"""On-disk batch state: files, batch metadata, retention and lifecycle.

The batch worker saves one metadata snapshot per replayed line, and the API
reads metadata while the worker rewrites it.  Both used to hit the disk from
the event loop, so a single batch could stall every interactive request.  The
store now:

  * keeps an authoritative in-memory copy of the batch metadata, so reads
    (``_load_batch``, ``list_batches``) never touch the disk once a batch is
    known -- one process, one writer, so the copy cannot go stale behind us;
  * coalesces metadata writes per batch and hands them to ``asyncio.to_thread``
    (last snapshot wins, writes stay ordered), retrying a locked target with
    ``asyncio.sleep`` instead of sleeping the event loop;
  * runs the retention scan (``prune_old`` / ``start``) in a worker thread.

A caller without a running event loop (startup code, unit tests) gets the
plain blocking write, which is what the batch worker already relied on.
"""
from __future__ import annotations

import asyncio
import contextlib
import copy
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
_TERMINAL_STATUSES = frozenset({"completed", "failed", "cancelled"})
_RESUMABLE_STATUSES = frozenset({"validating", "in_progress"})
# Windows refuse de remplacer une cible ouverte en lecture : un poll HTTP peut
# lire le .json pendant que le worker le reecrit. On retente au lieu de laisser
# le worker mourir sur un acces transitoire (5 tentatives, 5 ms puis doublement).
_REPLACE_ATTEMPTS = 5
_REPLACE_BACKOFF_S = 0.005
# Bornes memoire : la retention supprime les lots anciens, ces plafonds
# protegent d'un etat disque laisse longtemps sans prune.
_MAX_CACHED_BATCHES = 1024
_MAX_CACHED_FILES = 4096


# -- blocking primitives (run in a worker thread) --------------------------- #
def _read_meta_file(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def _write_tmp_file(tmp: Path, payload: str) -> None:
    tmp.write_text(payload, encoding="utf-8")


def _replace_file(tmp: Path, path: Path) -> None:
    """Publish `tmp` as `path`; raises PermissionError if a reader holds it."""
    tmp.replace(path)


def _unlink_file(path: Path) -> None:
    path.unlink(missing_ok=True)


def _replace_with_retry(tmp: Path, path: Path) -> None:
    """Blocking publish, for callers that hold no event loop to protect."""
    for attempt in range(_REPLACE_ATTEMPTS):
        try:
            _replace_file(tmp, path)
            return
        except PermissionError:
            if attempt == _REPLACE_ATTEMPTS - 1:
                with contextlib.suppress(OSError):
                    _unlink_file(tmp)
                raise
            time.sleep(_REPLACE_BACKOFF_S * (2**attempt))


class BatchStoreMixin:
    """JSONL files and batch metadata persisted under the state directory."""

    # -- in-memory state ---------------------------------------------------- #
    def _io_state(self) -> dict[str, Any]:
        """Lazily created store state (the mixin owns no __init__ hook)."""
        state = self.__dict__.get("_io")
        if state is None:
            state = {
                "cache": {},  # batch id -> metadata (authoritative copy)
                "lines": {},  # file id -> line count of the input file
                "pending": {},  # batch id -> (path, payload) awaiting a write
                "writer": None,  # asyncio.Task draining `pending`
                "loop": None,  # loop that task belongs to
                "warm": False,  # cache seeded from one directory scan
            }
            self.__dict__["_io"] = state
        return state

    def _trim_cache(self) -> None:
        cache = self._io_state()["cache"]
        while len(cache) > _MAX_CACHED_BATCHES:
            cache.pop(next(iter(cache)))

    def _cache_meta(self, batch_id: str, meta: dict[str, Any]) -> None:
        """Publish one metadata snapshot; reads never see the disk version."""
        self._io_state()["cache"][batch_id] = copy.deepcopy(meta)
        self._trim_cache()

    def _remember_lines(self, file_id: str, count: int) -> None:
        lines = self._io_state()["lines"]
        lines[file_id] = count
        while len(lines) > _MAX_CACHED_FILES:
            lines.pop(next(iter(lines)))

    def _warm_cache(self) -> None:
        """Seed the cache from the directory once, then never rescan for reads."""
        state = self._io_state()
        if state["warm"]:
            return
        state["warm"] = True
        for p in (self.dir / "batches").glob("*.json"):
            try:
                meta = _read_meta_file(p)
            except Exception:  # noqa: BLE001 - one corrupt file must not hide the rest
                continue
            key = meta.get("id") if isinstance(meta.get("id"), str) else p.stem
            # setdefault: a snapshot already in memory may be newer than the file.
            state["cache"].setdefault(key, meta)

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

    def _write_meta_now(self, path: Path, payload: str) -> None:
        """Blocking write, used only when no event loop is running."""
        tmp = path.with_suffix(f".{uuid.uuid4().hex}.tmp")
        _write_tmp_file(tmp, payload)
        _replace_with_retry(tmp, path)

    async def _write_meta_async(self, path: Path, payload: str) -> None:
        """Same write, off the loop, with an async retry on a locked target."""
        # Nom unique par ecriture : deux sauvegardes concurrentes du meme lot
        # (worker + annulation) ne doivent pas se partager un .tmp fixe.
        tmp = path.with_suffix(f".{uuid.uuid4().hex}.tmp")
        await asyncio.to_thread(_write_tmp_file, tmp, payload)
        for attempt in range(_REPLACE_ATTEMPTS):
            try:
                await asyncio.to_thread(_replace_file, tmp, path)
                return
            except PermissionError:
                if attempt == _REPLACE_ATTEMPTS - 1:
                    with contextlib.suppress(OSError):
                        await asyncio.to_thread(_unlink_file, tmp)
                    raise
                await asyncio.sleep(_REPLACE_BACKOFF_S * (2**attempt))

    def _drain_pending_sync(self) -> None:
        """Finish the queued writes in the calling thread (no loop available)."""
        pending = self._io_state()["pending"]
        while pending:
            batch_id = next(iter(pending))
            path, payload = pending.pop(batch_id)
            try:
                self._write_meta_now(path, payload)
            except OSError as exc:
                LOG.error("batch %s: cannot persist metadata: %s", batch_id, exc)

    async def _drain_pending(self) -> None:
        state = self._io_state()
        pending = state["pending"]
        try:
            while pending:
                batch_id = next(iter(pending))
                path, payload = pending.pop(batch_id)
                try:
                    await self._write_meta_async(path, payload)
                except OSError as exc:
                    # Un disque qui refuse une ecriture ne doit pas tuer le
                    # drain : les autres lots attendent leur tour.
                    LOG.error("batch %s: cannot persist metadata: %s", batch_id, exc)
        finally:
            # Tache annulee (fermeture de boucle) : les ecritures restantes
            # partent ici, en bloquant, plutot que d'etre perdues.
            if pending:
                self._drain_pending_sync()
            state["writer"] = None

    def _save_batch(self, batch_id: str, meta: dict[str, Any]) -> None:
        """Persist one batch snapshot without blocking the event loop.

        The in-memory copy is updated immediately -- it is what every read
        returns -- and the file write is coalesced per batch: only the latest
        snapshot of a batch has to reach the disk, and a new snapshot of the
        same batch may arrive while the previous one is being written.
        """
        path = self._batch_path(batch_id)
        payload = json.dumps(meta)
        state = self._io_state()
        self._cache_meta(batch_id, meta)
        try:
            loop = asyncio.get_running_loop()
        except RuntimeError:  # startup code, scripts, unit tests
            self._write_meta_now(path, payload)
            return
        if state["loop"] is not loop:
            # Une boucle precedente s'est fermee avec des ecritures en vol :
            # on les termine ici pour ne rien perdre silencieusement.
            state["loop"] = loop
            if state["pending"]:
                self._drain_pending_sync()
        state["pending"][batch_id] = (path, payload)
        writer = state["writer"]
        if writer is None or writer.done():
            state["writer"] = loop.create_task(self._drain_pending())

    async def flush_store(self) -> None:
        """Wait until the offloaded metadata writes have reached the disk."""
        state = self._io_state()
        writer = state["writer"]
        if writer is None or writer.done():
            return
        if state["loop"] is not asyncio.get_running_loop():
            # La tache appartient a une boucle fermee : elle ne peut plus etre
            # attendue. Les ecritures restantes partent ici, en bloquant.
            self._drain_pending_sync()
            return
        with contextlib.suppress(asyncio.CancelledError):
            await asyncio.shield(writer)

    def _load_batch(self, batch_id: str) -> dict[str, Any] | None:
        cached = self._io_state()["cache"].get(batch_id)
        if cached is not None:
            return copy.deepcopy(cached)
        path = self._batch_path(batch_id)  # ValueError on an invalid id
        try:
            meta = _read_meta_file(path)
        except ValueError:
            raise
        except Exception:
            return None
        self._cache_meta(batch_id, meta)
        return copy.deepcopy(meta)

    # -- retention ---------------------------------------------------------- #
    def _prune_blocking(self, cutoff: float) -> tuple[list[str], dict[str, dict[str, Any]]]:
        """Blocking scan: delete stale lots, return (removed ids, metadata kept).

        Returning what the scan read lets the caller refresh the in-memory
        cache from the same pass, instead of walking the directory again.
        """
        removed: list[str] = []
        kept: dict[str, dict[str, Any]] = {}
        for p in (self.dir / "batches").glob("*.json"):
            try:
                meta = _read_meta_file(p)
            except Exception:  # noqa: BLE001 - skip one corrupt file, keep pruning
                continue
            key = meta.get("id") if isinstance(meta.get("id"), str) else p.stem
            finished_at = (
                meta.get("completed_at") or meta.get("cancelled_at") or meta.get("created_at") or 0
            )
            if meta.get("status") not in _TERMINAL_STATUSES or finished_at >= cutoff:
                kept[key] = meta
                continue
            for name in ("input_file_id", "output_file_id", "error_file_id"):
                fid = meta.get(name)
                if fid:
                    with contextlib.suppress(OSError, ValueError):
                        self._file_path(fid).unlink()
            with contextlib.suppress(OSError):
                p.unlink()
                removed.append(key)
        return removed, kept

    def _apply_prune(self, removed: list[str], kept: dict[str, dict[str, Any]]) -> None:
        state = self._io_state()
        cache = state["cache"]
        for batch_id in removed:
            cache.pop(batch_id, None)
        for batch_id, meta in kept.items():
            # setdefault : un instantane en memoire peut etre plus recent.
            if batch_id not in cache:
                cache[batch_id] = copy.deepcopy(meta)
        self._trim_cache()

    def prune_old(self, max_age_s: float = RETENTION_S, now: float | None = None) -> int:
        """Delete terminal batches and their files older than max_age_s."""
        cutoff = (time.time() if now is None else now) - max_age_s
        removed, kept = self._prune_blocking(cutoff)
        self._apply_prune(removed, kept)
        return len(removed)

    async def start(self) -> None:
        """Prune old batches and resume unfinished batches from the running loop."""
        removed, kept = await asyncio.to_thread(self._prune_blocking, time.time() - RETENTION_S)
        self._apply_prune(removed, kept)
        # Le scan a lu tous les fichiers de lots : le cache est complet.
        self._io_state()["warm"] = True
        for batch_id, meta in kept.items():
            if meta.get("status") in _RESUMABLE_STATUSES:
                LOG.info("resuming batch %s after restart", batch_id)
                self._spawn_batch(batch_id)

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
        # Le compte est deja connu : create_batch n'a pas a relire le fichier
        # qu'on vient d'ecrire (l'adaptateur le fait a chaque groupe de requetes).
        self._remember_lines(file_id, len(lines))
        return {
            "id": file_id,
            "object": "file",
            "bytes": len(content),
            "created_at": int(time.time()),
            "filename": filename or "batch_input.jsonl",
            "purpose": purpose,
            "status": "uploaded",
        }

    def _input_line_count(self, file_id: str, path: Path) -> int:
        known = self._io_state()["lines"].get(file_id)
        if known is not None:
            return known
        if not path.exists():
            raise ValueError(f"unknown input file {file_id}")
        count = len([line for line in path.read_text(encoding="utf-8").splitlines() if line.strip()])
        self._remember_lines(file_id, count)
        return count

    def create_batch(self, input_file_id: str, endpoint: str, completion_window: str) -> dict[str, Any]:
        if endpoint != "/v1/chat/completions":
            raise ValueError(f"unsupported endpoint {endpoint!r}")
        if completion_window != "24h":
            raise ValueError(f"unsupported completion_window {completion_window!r}")
        total = self._input_line_count(input_file_id, self._file_path(input_file_id))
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
        self._warm_cache()
        items = [copy.deepcopy(meta) for meta in self._io_state()["cache"].values()]
        items.sort(key=lambda m: m.get("created_at", 0), reverse=True)
        return items[: max(1, limit)]

    def cancel_batch(self, batch_id: str) -> dict[str, Any] | None:
        meta = self._load_batch(batch_id)
        if meta is None:
            return None
        if meta.get("status") not in _TERMINAL_STATUSES:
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
