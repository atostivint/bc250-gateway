"""A Realtime speech session must keep the card against low-priority work.

BC-250 incident: a phone call woke the card, the gateway then admitted
Hindsight's opportunistic chat requests on llama-swap's `pack` group, and the
speech server's TTS warmup (llama-swap `audio` group) timed out every time, so
the speech server never listened and the call stayed silent. Low-priority
work is now refused with reason `speech` (and parked low tickets stay parked)
from the first await of a Realtime session until its last.
"""
from __future__ import annotations

import asyncio
import threading
import time

from fastapi.testclient import TestClient

import gateway as gwmod
from config import Client, Config


async def test_check_low_admission_refuses_while_speech_holds(tmp_path):
    gw = gwmod.Gateway(Config(low_allow_when_awake=True, speech_idle_timeout=300.0))
    gw.cfg.models_cache = str(tmp_path / "models.json")
    gw.state = "ready"
    try:
        gw.speech_holds = 1
        assert await gw.check_low_admission() == (False, 30, "speech")
        gw.speech_holds = 0
        gw.pending_speech_sessions = 1
        assert await gw.check_low_admission() == (False, 30, "speech")
        gw.pending_speech_sessions = 0
        gw.active_speech_sessions = 1
        assert await gw.check_low_admission() == (False, 30, "speech")
        gw.active_speech_sessions = 0
        assert await gw.check_low_admission() == (True, 0, "opportunistic")
    finally:
        await gw._client.aclose()


async def test_scheduler_low_hold_parks_low_but_not_high(tmp_path):
    gw = gwmod.Gateway(Config(backend_slots=1, low_slots=1, park_timeout=5.0))
    gw.cfg.models_cache = str(tmp_path / "models.json")
    try:
        gw.speech_holds = 1
        low_task = asyncio.create_task(gw.sched.acquire("low"))
        await asyncio.sleep(0.05)
        assert not low_task.done(), "low ticket admitted while speech holds the card"
        high = await asyncio.wait_for(gw.sched.acquire("high"), 1.0)
        high.release()
        await asyncio.sleep(0.05)
        assert not low_task.done()

        gw.speech_holds = 0
        gw.sched.dispatch()
        ticket = await asyncio.wait_for(low_task, 1.0)
        ticket.release()
    finally:
        await gw._client.aclose()


def test_realtime_websocket_holds_low_work_until_it_ends(tmp_path, monkeypatch):
    cfg = Config(
        low_allow_when_awake=True,
        clients=[
            Client(name="elektro", key="k-hi", priority="high"),
            Client(name="hindsight", key="k-low", priority="low"),
        ],
        speech_url="ws://127.0.0.1:1",
        speech_start_command=[],
    )
    cfg.backend_url = "http://127.0.0.1:1"
    cfg.models_cache = str(tmp_path / "models.json")
    gw = gwmod.Gateway(cfg)
    gw.state = "ready"

    release = threading.Event()

    async def fake_wait_for_speech(_gw, _url, _timeout):
        while not release.is_set():
            await asyncio.sleep(0.01)
        return False

    monkeypatch.setattr("speech._wait_for_speech", fake_wait_for_speech)
    app = gwmod.build_app(gw)
    low_headers = {"Authorization": "Bearer k-low"}
    body = {"model": "chat-model", "messages": [{"role": "user", "content": "hi"}]}

    try:
        with TestClient(app) as client:
            with client.websocket_connect(
                    "/v1/realtime", headers={"Authorization": "Bearer k-hi"}) as _ws:
                deadline = time.monotonic() + 2.0
                while gw.pending_speech_sessions != 1 and time.monotonic() < deadline:
                    time.sleep(0.01)
                assert gw.pending_speech_sessions == 1
                assert gw.speech_holds == 1
                assert gw.speech_holds_card() is True

                r = client.post("/v1/chat/completions", headers=low_headers, json=body)
                assert r.status_code == 503, r.text
                assert r.json()["error"]["message"] == "low-priority deferred (speech)"
                assert r.json()["error"]["type"] == "off_peak_deferred"
                release.set()
            # A refused request never reaches the upstream; wait for the ws
            # handler's finally to run before reading the counters.
            deadline = time.monotonic() + 2.0
            while (gw.speech_holds or gw.pending_speech_sessions) and time.monotonic() < deadline:
                time.sleep(0.01)
        assert gw.speech_holds == 0
        assert gw.pending_speech_sessions == 0
        assert gw.active_speech_sessions == 0
        assert gw.speech_holds_card() is False
        assert asyncio.run(gw.check_low_admission()) == (True, 0, "opportunistic")
    finally:
        release.set()
        asyncio.run(gw._client.aclose())


async def test_pending_speech_session_cannot_be_stopped(tmp_path):
    gw = gwmod.Gateway(Config(speech_stop_command=["stop"], speech_url="ws://127.0.0.1:1"))
    gw.cfg.models_cache = str(tmp_path / "models.json")
    calls: list[list[str]] = []

    async def fake_run(argv, timeout):
        calls.append(list(argv))
        return 0

    gw._run = fake_run
    gw.speech_running = True
    gw.pending_speech_sessions = 1
    try:
        assert await gw.stop_speech_if_running("test") is False
        assert calls == []
        assert gw.speech_running is True
        gw.pending_speech_sessions = 0
        assert await gw.stop_speech_if_running("test") is True
        assert calls == [["stop"]]
    finally:
        await gw._client.aclose()


async def test_preempt_unloads_background_unless_high_priority_waits(tmp_path):
    gw = gwmod.Gateway(gwmod.Config(
        backend_slots=1, low_slots=1, backend_url="http://llama-swap.test/",
    ))
    original = gw._client
    calls: list[str] = []

    class FakeResp:
        status_code = 200

    class FakeClient:
        async def post(self, url, timeout=5.0):
            calls.append(url)
            return FakeResp()

    gw._client = FakeClient()  # type: ignore[assignment]
    try:
        assert await gw.preempt_background_for_speech() is True
        assert calls == ["http://llama-swap.test/api/models/unload"]

        held = await gw.sched.acquire("high")
        try:
            assert await gw.preempt_background_for_speech() is False
            assert len(calls) == 1
        finally:
            held.release()

        gw.last_speech_preempt_at = 0.0
        assert await gw.preempt_background_for_speech() is True
        assert len(calls) == 2

        gw.speech_holds = 2
        gw.last_speech_preempt_at = 0.0
        assert await gw.preempt_background_for_speech() is False
        gw.speech_holds = 0
    finally:
        await original.aclose()


async def test_preempt_fails_open_when_unload_errors(tmp_path):
    gw = gwmod.Gateway(gwmod.Config(
        backend_slots=1, low_slots=1, backend_url="http://llama-swap.test",
    ))
    original = gw._client

    class BrokenClient:
        async def post(self, url, timeout=5.0):
            raise RuntimeError("connection refused")

    gw._client = BrokenClient()  # type: ignore[assignment]
    try:
        assert await gw.preempt_background_for_speech() is False
    finally:
        await original.aclose()
