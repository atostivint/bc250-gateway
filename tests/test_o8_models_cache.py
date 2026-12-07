"""Item O8 — the /v1/models disk cache must never block the event loop.

``models_cache`` hands the blocking catalog read and write to
``asyncio.to_thread``. These tests pin that contract: a slow write leaves the
loop free to run other tasks, the write stays atomic and mirrored in memory,
failures are logged rather than raised, and the startup read happens off the
main thread.
"""
from __future__ import annotations

import asyncio
import contextlib
import json
import logging
import pathlib
import sys
import tempfile
import threading
import time

import httpx
from fastapi.testclient import TestClient

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
import gateway
import models_cache

CATALOG = {"object": "list", "data": [{"id": "qwen-local"}, {"id": "gemma-local"}]}


@contextlib.contextmanager
def cache_path():
    """A catalog path whose parent directory does not exist yet."""
    with tempfile.TemporaryDirectory() as tmp:
        yield pathlib.Path(tmp) / "state" / "models.json"


def make_gateway(path: pathlib.Path) -> gateway.Gateway:
    return gateway.Gateway(gateway.Config(models_cache=str(path)))


# --------------------------------------------------------------------------- #
# read path
# --------------------------------------------------------------------------- #
def test_load_reads_the_catalog_on_a_worker_thread(monkeypatch) -> None:
    with cache_path() as path:
        path.parent.mkdir(parents=True)
        path.write_text(json.dumps(CATALOG))
        real_read = models_cache._read_cache_file
        seen: dict[str, object] = {}

        def spy_read(target: str) -> object:
            seen["thread"] = threading.current_thread()
            return real_read(target)

        monkeypatch.setattr(models_cache, "_read_cache_file", spy_read)
        gw = make_gateway(path)
        try:
            assert gw._models_cache == CATALOG
        finally:
            asyncio.run(gw._client.aclose())

        thread = seen["thread"]
        assert isinstance(thread, threading.Thread)
        assert thread is not threading.main_thread(), "startup read blocked the caller"


def test_load_treats_missing_or_corrupt_catalog_as_empty() -> None:
    with cache_path() as path:
        missing = make_gateway(path)
        try:
            assert missing._models_cache is None
            # Without a cached catalog no model may be rejected as unknown.
            assert missing.model_known("whatever") is True
        finally:
            asyncio.run(missing._client.aclose())

        path.parent.mkdir(parents=True)
        path.write_text("{not json")
        corrupt = make_gateway(path)
        try:
            assert corrupt._models_cache is None
            assert corrupt.model_known("whatever") is True
        finally:
            asyncio.run(corrupt._client.aclose())


async def test_load_inside_a_running_loop_still_populates_the_cache() -> None:
    with cache_path() as path:
        path.parent.mkdir(parents=True)
        path.write_text(json.dumps(CATALOG))
        gw = make_gateway(path)
        try:
            assert gw._models_cache == CATALOG
        finally:
            await gw._client.aclose()


# --------------------------------------------------------------------------- #
# write path
# --------------------------------------------------------------------------- #
async def test_store_keeps_the_loop_ticking_during_a_slow_write(monkeypatch) -> None:
    with cache_path() as path:
        gw = make_gateway(path)
        real_write = models_cache._write_cache_file
        seen: dict[str, object] = {}

        def slow_write(target: str, payload: dict) -> None:
            seen["thread"] = threading.current_thread()
            time.sleep(0.2)
            real_write(target, payload)

        monkeypatch.setattr(models_cache, "_write_cache_file", slow_write)
        ticks = 0

        async def ticker() -> None:
            nonlocal ticks
            while True:
                ticks += 1
                await asyncio.sleep(0.01)

        task = asyncio.create_task(ticker())
        try:
            await gw._store_models_cache(CATALOG)
        finally:
            task.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await task
            await gw._client.aclose()

        assert gw._models_cache == CATALOG
        assert json.loads(path.read_text()) == CATALOG
        # 0.2s of disk work against a 10ms heartbeat: a blocked loop ticks ~0.
        assert ticks >= 10, ticks
        thread = seen["thread"]
        assert isinstance(thread, threading.Thread)
        assert thread is not threading.main_thread(), "cache write ran on the loop"


async def test_store_is_atomic_and_round_trips_through_a_fresh_gateway() -> None:
    with cache_path() as path:
        gw = make_gateway(path)
        try:
            await gw._store_models_cache(CATALOG)
        finally:
            await gw._client.aclose()

        # No leftover .tmp next to the catalog: the rename replaced it.
        assert [p.name for p in path.parent.iterdir()] == ["models.json"]

        reloaded = make_gateway(path)
        try:
            assert reloaded._models_cache == CATALOG
            assert reloaded.model_known("qwen-local") is True
            assert reloaded.model_known("absent") is False
        finally:
            await reloaded._client.aclose()


async def test_store_logs_write_failure_and_keeps_the_memory_cache(
    monkeypatch, caplog
) -> None:
    with cache_path() as path:
        gw = make_gateway(path)

        def failing_write(target: str, payload: dict) -> None:
            raise OSError("disk full")

        monkeypatch.setattr(models_cache, "_write_cache_file", failing_write)
        try:
            with caplog.at_level(logging.WARNING, logger="bc250-gateway"):
                await gw._store_models_cache(CATALOG)
            assert gw._models_cache == CATALOG
            assert "models cache write failed: disk full" in caplog.text
            assert not path.exists()
        finally:
            await gw._client.aclose()


# --------------------------------------------------------------------------- #
# endpoint contract
# --------------------------------------------------------------------------- #
def test_models_endpoint_persists_the_catalog() -> None:
    with cache_path() as path:
        gw = make_gateway(path)
        gw.state = "ready"

        async def handler(request: httpx.Request) -> httpx.Response:
            return httpx.Response(
                200, json=CATALOG, headers={"content-type": "application/json"}
            )

        gw._client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
        app = gateway.build_app(gw)
        try:
            with TestClient(app) as client:
                response = client.get("/v1/models")
            assert response.status_code == 200
            assert response.json() == CATALOG
            # The endpoint awaits the store: the disk is up to date on return.
            assert gw._models_cache == CATALOG
            assert json.loads(path.read_text()) == CATALOG
        finally:
            asyncio.run(gw._client.aclose())
