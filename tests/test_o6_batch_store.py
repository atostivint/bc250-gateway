"""O6: non-blocking disk I/O for the batch store (batch/store.py).

The batch worker saves one metadata snapshot per replayed line and the API
reads metadata while it does, so nothing in the store may block the event loop.
These tests pin the three properties the rewrite relies on:

  * metadata writes run in a worker thread (``asyncio.to_thread``) and the loop
    keeps running while they are in flight;
  * a target locked by a reader is retried with ``asyncio.sleep``, never with a
    blocking ``time.sleep`` on the loop, and a permanent failure is logged
    instead of killing the drain;
  * reads are served from the in-memory copy (authoritative, defensive copy),
    so no read touches the disk once a batch is known.
"""
from __future__ import annotations

import asyncio
import json
import threading
import time
import uuid
from pathlib import Path
from typing import Any

import pytest

from batch import store as batch_store
from batch.store import BatchStoreMixin


class StoreHost(BatchStoreMixin):
    """Minimal host: the store mixin only needs a state dir and a spawn hook."""

    def __init__(self, state_dir: Path) -> None:
        self.dir = state_dir
        (state_dir / "files").mkdir(parents=True, exist_ok=True)
        (state_dir / "batches").mkdir(exist_ok=True)
        self.tasks: dict[str, Any] = {}
        self._done_events: dict[str, Any] = {}
        self.spawned: list[str] = []

    def _spawn_batch(self, batch_id: str) -> None:  # provided by the worker mixin
        self.spawned.append(batch_id)


def make_store(tmp_path: Path) -> StoreHost:
    return StoreHost(tmp_path / f"batch-{uuid.uuid4().hex[:8]}")


def meta(batch_id: str, status: str = "in_progress", **extra: Any) -> dict[str, Any]:
    payload: dict[str, Any] = {
        "id": batch_id,
        "object": "batch",
        "status": status,
        "endpoint": "/v1/chat/completions",
        "completion_window": "24h",
        "input_file_id": "file_in",
        "output_file_id": None,
        "error_file_id": None,
        "created_at": 1000,
        "in_progress_at": 1000,
        "completed_at": None,
        "request_counts": {"total": 1, "completed": 0, "failed": 0},
    }
    payload.update(extra)
    return payload


def read_meta(store: StoreHost, batch_id: str) -> dict[str, Any]:
    return json.loads(store._batch_path(batch_id).read_text(encoding="utf-8"))


def write_meta_directly(store: StoreHost, batch_id: str, payload: dict[str, Any]) -> None:
    store._batch_path(batch_id).write_text(json.dumps(payload), encoding="utf-8")


# -- offloaded writes ------------------------------------------------------- #
def test_save_batch_writes_off_the_loop_and_flush_store_publishes_it(tmp_path, monkeypatch) -> None:
    store = make_store(tmp_path)
    write_threads: list[int] = []
    real_write = batch_store._write_tmp_file

    def stalling_write(tmp: Path, payload: str) -> None:
        write_threads.append(threading.get_ident())
        time.sleep(0.02)  # a disk that stalls must not stall the loop
        real_write(tmp, payload)

    monkeypatch.setattr(batch_store, "_write_tmp_file", stalling_write)
    batch_id = "batch_offload"

    async def scenario() -> tuple[int, int]:
        loop_thread = threading.get_ident()
        ticks = 0

        async def ticker() -> None:
            nonlocal ticks
            while True:
                ticks += 1
                await asyncio.sleep(0.002)

        task = asyncio.create_task(ticker())
        try:
            store._save_batch(batch_id, meta(batch_id))
            await store.flush_store()
        finally:
            task.cancel()
        return loop_thread, ticks

    loop_thread, ticks = asyncio.run(scenario())

    assert write_threads and all(tid != loop_thread for tid in write_threads)
    assert ticks >= 3, "the event loop kept processing tasks while the write ran"
    assert read_meta(store, batch_id)["id"] == batch_id


def test_locked_target_is_retried_with_asyncio_sleep(tmp_path, monkeypatch) -> None:
    store = make_store(tmp_path)
    attempts: list[int] = []
    real_replace = batch_store._replace_file

    def flaky_replace(tmp: Path, path: Path) -> None:
        attempts.append(threading.get_ident())
        if len(attempts) < 3:
            raise PermissionError("a reader still holds the file")
        real_replace(tmp, path)

    monkeypatch.setattr(batch_store, "_replace_file", flaky_replace)
    batch_id = "batch_retry"

    async def scenario() -> tuple[int, int]:
        loop_thread = threading.get_ident()
        store._save_batch(batch_id, meta(batch_id, "completed"))
        writer = store._io_state()["writer"]
        ticks = 0
        while not writer.done():
            ticks += 1
            await asyncio.sleep(0.001)
        await store.flush_store()
        return loop_thread, ticks

    loop_thread, ticks = asyncio.run(scenario())

    assert len(attempts) == 3
    assert all(tid != loop_thread for tid in attempts)
    assert ticks >= 2, "the retry backoff let the loop run instead of sleeping it"
    assert read_meta(store, batch_id)["status"] == "completed"


def test_permanent_replace_failure_is_logged_not_raised(tmp_path, monkeypatch) -> None:
    store = make_store(tmp_path)
    attempts: list[str] = []

    def locked_forever(tmp: Path, path: Path) -> None:
        attempts.append(str(path))
        raise PermissionError("locked forever")

    monkeypatch.setattr(batch_store, "_replace_file", locked_forever)
    batch_id = "batch_locked"
    write_meta_directly(store, batch_id, meta(batch_id, "in_progress"))

    async def scenario() -> None:
        store._save_batch(batch_id, meta(batch_id, "completed"))
        await store.flush_store()

    asyncio.run(scenario())

    assert len(attempts) == batch_store._REPLACE_ATTEMPTS
    assert not store._batch_path(batch_id).with_suffix(".tmp").exists()
    assert list((store.dir / "batches").glob("*.tmp")) == []
    # Un disque qui refuse l'ecriture ne fait pas perdre l'etat en memoire.
    assert store._load_batch(batch_id)["status"] == "completed"
    assert read_meta(store, batch_id)["status"] == "in_progress"


def test_repeated_saves_coalesce_and_keep_the_last_snapshot(tmp_path, monkeypatch) -> None:
    store = make_store(tmp_path)
    writes: list[int] = []
    real_write = batch_store._write_tmp_file

    def counting_write(tmp: Path, payload: str) -> None:
        writes.append(threading.get_ident())
        real_write(tmp, payload)

    monkeypatch.setattr(batch_store, "_write_tmp_file", counting_write)
    batch_id = "batch_coalesce"

    async def scenario() -> None:
        for index in range(6):
            store._save_batch(batch_id, meta(batch_id, f"step-{index}"))
            await asyncio.sleep(0)
        await store.flush_store()

    asyncio.run(scenario())

    assert 1 <= len(writes) <= 6, "snapshots of one batch are coalesced, never reordered"
    assert read_meta(store, batch_id)["status"] == "step-5"
    assert store._io_state()["pending"] == {}


def test_save_batch_without_a_running_loop_writes_immediately(tmp_path) -> None:
    store = make_store(tmp_path)
    batch_id = "batch_sync"
    store._save_batch(batch_id, meta(batch_id, "completed"))
    assert read_meta(store, batch_id)["status"] == "completed"
    assert store._io_state()["pending"] == {}


def test_save_batch_without_a_loop_still_raises_permission_error(tmp_path, monkeypatch) -> None:
    store = make_store(tmp_path)
    attempts: list[str] = []

    def locked_forever(tmp: Path, path: Path) -> None:
        attempts.append(str(path))
        raise PermissionError("locked forever")

    monkeypatch.setattr(batch_store, "_replace_file", locked_forever)
    batch_id = "batch_sync_locked"
    with pytest.raises(PermissionError):
        store._save_batch(batch_id, meta(batch_id))
    assert len(attempts) == batch_store._REPLACE_ATTEMPTS
    assert list((store.dir / "batches").glob("*.tmp")) == []


# -- cached reads ----------------------------------------------------------- #
def test_load_batch_reads_the_disk_once_then_serves_the_cache(tmp_path, monkeypatch) -> None:
    store = make_store(tmp_path)
    batch_id = "batch_cached"
    write_meta_directly(store, batch_id, meta(batch_id, "completed"))
    reads: list[str] = []
    real_read = batch_store._read_meta_file

    def counting_read(path: Path) -> dict[str, Any]:
        reads.append(str(path))
        return real_read(path)

    monkeypatch.setattr(batch_store, "_read_meta_file", counting_read)

    first = store._load_batch(batch_id)
    second = store._load_batch(batch_id)
    assert first is not None and first["status"] == "completed"
    assert second == first
    assert len(reads) == 1


def test_load_batch_returns_a_copy_so_callers_cannot_corrupt_the_cache(tmp_path) -> None:
    store = make_store(tmp_path)
    batch_id = "batch_copy"
    store._save_batch(batch_id, meta(batch_id, "completed"))
    loaded = store._load_batch(batch_id)
    assert loaded is not None
    loaded["status"] = "tampered"
    assert store._load_batch(batch_id)["status"] == "completed"


def test_load_batch_keeps_its_error_contract(tmp_path) -> None:
    store = make_store(tmp_path)
    assert store._load_batch("batch_missing") is None
    with pytest.raises(ValueError):
        store._load_batch("../etc/passwd")
    store._batch_path("batch_corrupt").write_text("{not json", encoding="utf-8")
    with pytest.raises(ValueError):
        store._load_batch("batch_corrupt")


def test_list_batches_needs_no_disk_once_the_cache_is_warm(tmp_path, monkeypatch) -> None:
    store = make_store(tmp_path)
    for index, created in enumerate((100, 300, 200)):
        store._save_batch(f"batch_{index}", meta(f"batch_{index}", "completed", created_at=created))
    store.list_batches()  # one scan to warm the cache, then never again
    reads: list[str] = []

    def exploding_read(path: Path) -> dict[str, Any]:
        reads.append(str(path))
        raise AssertionError("listing must not read the disk once the cache is warm")

    monkeypatch.setattr(batch_store, "_read_meta_file", exploding_read)

    data = store.list_batches(limit=2)
    assert [item["created_at"] for item in data] == [300, 200]
    assert len(store.list_batches(limit=1)) == 1
    assert len(store.list_batches(limit=0)) == 1
    assert reads == []


def test_list_batches_warms_from_the_directory_when_the_cache_is_cold(tmp_path) -> None:
    store = make_store(tmp_path)
    write_meta_directly(store, "batch_disk", meta("batch_disk", "completed"))
    assert [item["id"] for item in store.list_batches()] == ["batch_disk"]
    # Second call must not rescan: the disk is gone from the read path.
    write_meta_directly(store, "batch_late", meta("batch_late", "completed"))
    assert [item["id"] for item in store.list_batches()] == ["batch_disk"]


# -- retention off the loop ------------------------------------------------- #
def test_start_prunes_off_the_loop_and_resumes_unfinished_batches(tmp_path, monkeypatch) -> None:
    store = make_store(tmp_path)
    old = "batch_old"
    old_meta = meta(old, "completed", created_at=10, completed_at=10,
                    input_file_id="file_old_in", output_file_id="file_old_out")
    write_meta_directly(store, old, old_meta)
    for file_id in ("file_old_in", "file_old_out"):
        store._file_path(file_id).write_text("x\n", encoding="utf-8")
    running = "batch_running"
    running_meta = meta(running, "in_progress", created_at=int(time.time()))
    write_meta_directly(store, running, running_meta)

    scan_threads: list[int] = []
    real_read = batch_store._read_meta_file

    def thread_recording_read(path: Path) -> dict[str, Any]:
        scan_threads.append(threading.get_ident())
        return real_read(path)

    monkeypatch.setattr(batch_store, "_read_meta_file", thread_recording_read)

    async def scenario() -> int:
        await store.start()
        return threading.get_ident()

    loop_thread = asyncio.run(scenario())

    assert scan_threads and all(tid != loop_thread for tid in scan_threads)
    assert store.spawned == [running], "only unfinished batches are resumed"
    assert not store._batch_path(old).exists()
    assert not store._file_path("file_old_in").exists()
    assert not store._file_path("file_old_out").exists()
    assert store._load_batch(running)["status"] == "in_progress"
    assert store._load_batch(old) is None
    assert store._io_state()["warm"] is True


def test_prune_old_returns_the_removed_count_and_drops_the_cache(tmp_path) -> None:
    store = make_store(tmp_path)
    old, fresh = "batch_stale", "batch_recent"
    write_meta_directly(store, old, meta(old, "completed", created_at=1, completed_at=1))
    write_meta_directly(store, fresh, meta(fresh, "completed", created_at=5_000_000,
                                          completed_at=5_000_000))
    store._load_batch(fresh)  # cache both, the prune must evict the stale one
    store._load_batch(old)

    assert store.prune_old(max_age_s=1000, now=5_000_100) == 1
    assert not store._batch_path(old).exists()
    assert store._batch_path(fresh).exists()
    assert [item["id"] for item in store.list_batches()] == [fresh]


# -- input file line counts ------------------------------------------------- #
def test_create_batch_uses_the_cached_line_count_and_does_not_reread(tmp_path, monkeypatch) -> None:
    store = make_store(tmp_path)
    lines = [
        {"custom_id": f"c{i}", "method": "POST", "url": "/v1/chat/completions", "body": {"n": i}}
        for i in range(3)
    ]
    file_id = store.create_file("in.jsonl", "batch", ("\n".join(json.dumps(x) for x in lines) + "\n").encode())
    reads: list[str] = []
    real_read_text = Path.read_text

    def counting_read_text(self: Path, *args: Any, **kwargs: Any) -> str:
        reads.append(str(self))
        return real_read_text(self, *args, **kwargs)

    monkeypatch.setattr(Path, "read_text", counting_read_text)
    created = store.create_batch(file_id["id"], "/v1/chat/completions", "24h")

    assert created["request_counts"] == {"total": 3, "completed": 0, "failed": 0}
    assert reads == [], "create_batch must not re-read the file it just wrote"
    assert store.spawned == [created["id"]]
    assert store._load_batch(created["id"])["status"] == "in_progress"

    with pytest.raises(ValueError, match="unknown input file"):
        store.create_batch("file_missing", "/v1/chat/completions", "24h")


def test_create_batch_outside_the_cache_still_counts_the_file(tmp_path) -> None:
    store = make_store(tmp_path)
    other = StoreHost(store.dir.parent / f"{store.dir.name}-other")
    file_id = store.create_file("in.jsonl", "batch", (json.dumps(
        {"custom_id": "x", "method": "POST", "url": "/v1/chat/completions", "body": {}}
    ) + "\n").encode())["id"]
    # Another manager over the same directory: no line count in memory.
    other.dir = store.dir
    (other.dir / "files").mkdir(exist_ok=True)
    created = other.create_batch(file_id, "/v1/chat/completions", "24h")
    assert created["request_counts"]["total"] == 1
