"""O4: the speech cycle must never spawn a subprocess it does not need.

`Gateway._run` is replaced by a recorder, so every command the cycle would have
spawned is visible without starting a process. The TCP probe and the readiness
poll run against a real local listener, plus a fake stream to pin the socket
close handshake.
"""
from __future__ import annotations

import asyncio
import contextlib
import socket
from typing import Self

from config import Config
from gateway import Gateway
from power import PowerError
from speech import _speech_port_open, _wait_for_speech


class Recorder:
    """Stand-in for `Gateway._run`: remembers the argv it was asked to spawn."""

    def __init__(self, fail: bool = False) -> None:
        self.calls: list[list[str]] = []
        self.fail = fail

    async def __call__(self, argv: list[str], timeout: float) -> int:
        self.calls.append(list(argv))
        if self.fail:
            raise PowerError("boom")
        return 0


class Listener:
    """A real TCP listener standing in for the speech server."""

    def __init__(self) -> None:
        self.server: asyncio.AbstractServer | None = None
        self.url = ""
        self.connections = 0
        self.peer_closed = 0

    async def _handle(self, reader: asyncio.StreamReader,
                      writer: asyncio.StreamWriter) -> None:
        self.connections += 1
        with contextlib.suppress(OSError):
            await reader.read(1)  # b"" once the peer closed its side
            self.peer_closed += 1
        writer.close()
        with contextlib.suppress(OSError):
            await writer.wait_closed()

    async def __aenter__(self) -> Self:
        self.server = await asyncio.start_server(self._handle, "127.0.0.1", 0)
        port = self.server.sockets[0].getsockname()[1]
        self.url = f"ws://127.0.0.1:{port}"
        return self

    async def __aexit__(self, *exc: object) -> None:
        if self.server is not None:
            self.server.close()
            with contextlib.suppress(OSError):
                await self.server.wait_closed()


class FakeWriter:
    """Records how `_wait_for_speech` disposes of its probe connection."""

    def __init__(self) -> None:
        self.closed = False
        self.waited_closed = False

    def close(self) -> None:
        self.closed = True

    async def wait_closed(self) -> None:
        self.waited_closed = True


def dead_port() -> int:
    """A local port nothing listens on: bind it, learn the number, release it."""
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return sock.getsockname()[1]


def make_gateway(tmp_path, **overrides: object) -> Gateway:
    cfg = Config()
    cfg.models_cache = str(tmp_path / "models.json")
    for name, value in overrides.items():
        setattr(cfg, name, value)
    return Gateway(cfg)


@contextlib.asynccontextmanager
async def open_gateway(tmp_path, **overrides: object):
    """Gateway with a recording `_run`; closes the HTTP client on the way out."""
    gw = make_gateway(tmp_path, **overrides)
    recorder = Recorder()
    gw._run = recorder
    try:
        yield gw, recorder
    finally:
        await gw._client.aclose()


async def test_start_command_skipped_when_speech_already_up(tmp_path):
    async with Listener() as srv, open_gateway(
            tmp_path, speech_url=srv.url, speech_start_command=["start"]) as (gw, recorder):
        gw.speech_running = True

        assert await gw.ensure_speech_started() is True
        assert recorder.calls == [], "no start subprocess while the server listens"
        assert gw.speech_running is True


async def test_start_command_skipped_when_no_command_configured(tmp_path):
    async with open_gateway(tmp_path, speech_url=f"ws://127.0.0.1:{dead_port()}") as (gw, recorder):
        gw.speech_running = True

        assert await gw.ensure_speech_started() is True
        assert recorder.calls == []


async def test_start_command_runs_when_flag_set_but_port_dead(tmp_path):
    url = f"ws://127.0.0.1:{dead_port()}"
    async with open_gateway(
            tmp_path, speech_url=url, speech_start_command=["start"]) as (gw, recorder):
        gw.speech_running = True  # stale flag: the server died underneath

        assert await gw.ensure_speech_started() is True
        assert recorder.calls == [["start"]], "dead server must be restarted"
        assert gw.speech_running is True


async def test_start_command_runs_once_on_first_call(tmp_path):
    url = f"ws://127.0.0.1:{dead_port()}"
    async with open_gateway(
            tmp_path, speech_url=url, speech_start_command=["start"]) as (gw, recorder):
        assert await gw.ensure_speech_started() is True
        assert recorder.calls == [["start"]]
        assert gw.speech_running is True


async def test_start_failure_leaves_speech_stopped(tmp_path):
    gw = make_gateway(tmp_path, speech_url=f"ws://127.0.0.1:{dead_port()}",
                      speech_start_command=["start"])
    gw._run = Recorder(fail=True)
    try:
        assert await gw.ensure_speech_started() is False
        assert gw.speech_running is False
    finally:
        await gw._client.aclose()


async def test_stop_command_skipped_when_speech_not_running(tmp_path):
    async with open_gateway(tmp_path, speech_stop_command=["stop"]) as (gw, recorder):
        gw.speech_running = False

        assert await gw.stop_speech_if_running("idle") is False
        assert recorder.calls == [], "no stop subprocess when nothing runs"


async def test_stop_command_skipped_while_session_active(tmp_path):
    async with open_gateway(tmp_path, speech_stop_command=["stop"]) as (gw, recorder):
        gw.speech_running = True
        gw.active_speech_sessions = 1

        assert await gw.stop_speech_if_running("idle") is False
        assert recorder.calls == []


async def test_stop_command_runs_once_and_clears_flag(tmp_path):
    async with open_gateway(tmp_path, speech_stop_command=["stop"]) as (gw, recorder):
        gw.speech_running = True

        assert await gw.stop_speech_if_running("idle") is True
        assert recorder.calls == [["stop"]]
        assert gw.speech_running is False
        assert await gw.stop_speech_if_running("idle") is False
        assert recorder.calls == [["stop"]], "second stop must not spawn again"


async def test_wait_for_speech_accepts_live_listener_and_closes_probe(tmp_path):
    async with Listener() as srv, open_gateway(tmp_path) as (gw, _recorder):
        assert await _wait_for_speech(gw, srv.url, 5.0) is True
        for _ in range(100):
            if srv.peer_closed:
                break
            await asyncio.sleep(0.01)
        assert srv.peer_closed == 1, "probe socket never closed its side"


async def test_wait_for_speech_awaits_writer_wait_closed(tmp_path, monkeypatch):
    writer = FakeWriter()

    async def fake_open_connection(host: str, port: int, **kwargs: object):
        return object(), writer

    monkeypatch.setattr("asyncio.open_connection", fake_open_connection)
    gw = make_gateway(tmp_path)
    try:
        assert await _wait_for_speech(gw, "ws://speech.invalid:443", 1.0) is True
        assert writer.closed is True
        assert writer.waited_closed is True, "wait_closed() must be awaited"
    finally:
        await gw._client.aclose()


async def test_speech_port_open_is_false_without_host(tmp_path):
    assert await _speech_port_open("") is False


async def test_speech_port_open_is_false_on_dead_port():
    assert await _speech_port_open(f"ws://127.0.0.1:{dead_port()}", timeout=1.0) is False


async def test_speech_port_open_is_true_on_live_listener():
    async with Listener() as srv:
        assert await _speech_port_open(srv.url) is True
