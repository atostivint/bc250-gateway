"""Regression tests for the batch adapter wait timeout (HTTP 502 diagnostic)."""
from __future__ import annotations

import asyncio
import logging

import batch_api
from batch_api import BatchManager
from config import Config


class _GW:
    """Minimal gateway stub: the simulated timeout never reaches the backend."""

    async def check_low_admission(self):
        return True, 0, "opportunistic"

    async def ensure_ready(self, model: str | None = None) -> bool:
        return True

    def note_request(self, priority: str) -> None:
        pass

    async def note_backend_error(self, exc, where) -> None:
        raise AssertionError(f"unexpected backend error: {exc}")


def _manager(tmp_path, cfg):
    return BatchManager(
        tmp_path / "batch", _GW(), cfg,
        lambda request: object(),
        lambda cfg, path, body: False,
    )


def test_config_batch_adapter_timeout_default(tmp_path) -> None:
    path = tmp_path / "empty.toml"
    path.write_text("", encoding="utf-8")
    assert Config.load(str(path)).batch_adapter_timeout_s == 1800.0


def test_config_batch_adapter_timeout_override_and_clamp(tmp_path) -> None:
    path = tmp_path / "config.toml"
    path.write_text(
        "[batch]\nadapter_timeout_s = 45\nadapter_max_group = 5\n", encoding="utf-8"
    )
    cfg = Config.load(str(path))
    assert cfg.batch_adapter_timeout_s == 45.0
    assert cfg.batch_adapter_max_group == 5

    path.write_text("[batch]\nadapter_timeout_s = -1\n", encoding="utf-8")
    assert Config.load(str(path)).batch_adapter_timeout_s == 1.0


def test_manager_uses_configured_adapter_timeout(tmp_path) -> None:
    manager = _manager(tmp_path, Config(batch_adapter_timeout_s=7.5))
    assert manager.adapter_timeout_s == 7.5

    class BareCfg:
        backend_url = "http://backend:8080"

    assert _manager(tmp_path / "bare", BareCfg()).adapter_timeout_s == 1800.0


async def test_adapter_timeout_is_502_with_diagnostic(tmp_path, monkeypatch, caplog) -> None:
    manager = _manager(tmp_path, Config(batch_adapter_timeout_s=7.5))
    fut = asyncio.get_running_loop().create_future()
    manager.pending.append(({"model": "m", "messages": []}, fut))
    seen: list[float] = []

    async def fake_wait_for(aw, timeout):
        # Expire immediately and deterministically: no 300 s sleep, no orphan coroutine.
        aw.close()
        seen.append(timeout)
        raise asyncio.TimeoutError()

    monkeypatch.setattr(batch_api.asyncio, "wait_for", fake_wait_for)
    with caplog.at_level(logging.WARNING, logger="bc250-gateway.batch"):
        await manager._flush_group()

    assert seen == [7.5]
    status, payload, _headers = await fut
    assert status == 502
    message = payload["error"]["message"]
    assert message and "timeout" in message
    assert "7.5" in message
    assert "adapter timed out after 7.5s" in caplog.text
    assert "batch_" in caplog.text
