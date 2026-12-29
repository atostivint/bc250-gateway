"""The Realtime bridge must accept the WebSocket before a cold start.

Conduit's relay times out on the HTTP upgrade after a few seconds, so holding
the handshake while the BC-250 wakes turns a normal boot into five failed
connections. The socket is accepted first, then the wake proceeds.
"""
from __future__ import annotations

import asyncio
import threading
import time

from fastapi.testclient import TestClient

import gateway as gwmod
from config import Config


def test_speech_bridge_accepts_websocket_before_cold_start(tmp_path, monkeypatch):
    cfg = Config()
    cfg.backend_url = "http://127.0.0.1:1"
    cfg.speech_url = "ws://127.0.0.1:1"
    cfg.speech_start_command = []
    cfg.models_cache = str(tmp_path / "models.json")
    gw = gwmod.Gateway(cfg)
    gw.state = "asleep"

    release = threading.Event()

    async def slow_ensure_ready(*_args: object, **_kwargs: object) -> bool:
        while not release.is_set():
            await asyncio.sleep(0.01)
        return True

    async def fake_wait_for_speech(_gw, _url, _timeout) -> bool:
        return True

    monkeypatch.setattr(gw, "ensure_ready", slow_ensure_ready)
    monkeypatch.setattr("speech._wait_for_speech", fake_wait_for_speech)
    app = gwmod.build_app(gw)

    timer = threading.Timer(0.8, release.set)
    timer.start()
    started = time.monotonic()
    try:
        with TestClient(app) as client:
            with client.websocket_connect("/v1/realtime") as _ws:
                elapsed = time.monotonic() - started
                assert elapsed < 0.6, f"handshake waited {elapsed:.2f}s for the wake"
                release.set()
    finally:
        timer.cancel()
        release.set()
