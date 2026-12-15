"""On-demand speech-to-speech server and the OpenAI Realtime bridge."""
from __future__ import annotations

import asyncio
import contextlib
import json
import logging
import time
from collections.abc import Callable
from typing import TYPE_CHECKING, Any
from urllib.parse import quote

from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from websockets.asyncio.client import connect as ws_connect
from websockets.exceptions import ConnectionClosed

from power import PowerError

if TYPE_CHECKING:
    from gateway import Gateway

LOG = logging.getLogger("bc250-gateway")


class SpeechMixin:
    """Starts and stops the speech backend on demand."""

    async def _speech_already_up(self) -> bool:
        """True when the speech server was started and still accepts connections."""
        return self.speech_running and await _speech_port_open(self.cfg.speech_url)

    async def ensure_speech_started(self) -> bool:
        """Start the remote speech-to-speech service on demand when configured."""
        self.last_speech_activity = time.monotonic()
        if not self.cfg.speech_start_command:
            return True
        # Already up: skip the start command entirely. A cheap TCP probe guards
        # the cached flag, so a server that died underneath is restarted.
        if await self._speech_already_up():
            return True
        async with self._speech_lock:
            if await self._speech_already_up():
                return True
            try:
                await self._run(self.cfg.speech_start_command, self.cfg.speech_command_timeout)
                self.speech_running = True
                self.last_speech_activity = time.monotonic()
                return True
            except PowerError as exc:
                LOG.warning("speech start command failed: %s", exc)
                return False

    async def stop_speech_if_running(self, reason: str) -> bool:
        """Stop the remote speech-to-speech service if idle and no session is active."""
        if not self.cfg.speech_stop_command or self.active_speech_sessions > 0:
            return False
        # Nothing to stop: never spawn the stop command just to no-op.
        if not self.speech_running:
            return False
        async with self._speech_lock:
            if not self.speech_running or self.active_speech_sessions > 0:
                return False
            try:
                await self._run(self.cfg.speech_stop_command, self.cfg.speech_command_timeout)
                self.speech_running = False
                LOG.info("stopped speech server (%s)", reason)
                return True
            except PowerError as exc:
                LOG.warning("speech stop command failed (%s): %s", reason, exc)
                return False


def _speech_endpoint(url: str) -> tuple[str, int]:
    """TCP host and port of a speech backend URL."""
    from urllib.parse import urlsplit
    parts = urlsplit(url)
    host = parts.hostname or ""
    port = parts.port or (443 if parts.scheme == "wss" else 80)
    return host, port


async def _speech_port_open(url: str, timeout: float = 1.0) -> bool:
    """Cheap TCP probe: is the speech server already listening on its port?"""
    host, port = _speech_endpoint(url)
    if not host:
        return False
    try:
        _, writer = await asyncio.wait_for(
            asyncio.open_connection(host, port), timeout=timeout)
    except (OSError, TimeoutError):
        return False
    writer.close()
    with contextlib.suppress(OSError):
        await writer.wait_closed()
    return True


async def _wait_for_speech(gw: Gateway, url: str, timeout: float) -> bool:
    """Poll the speech server TCP port until it accepts connections or times out."""
    host, port = _speech_endpoint(url)
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        try:
            _, writer = await asyncio.wait_for(
                asyncio.open_connection(host, port), timeout=2.0)
            writer.close()
            # Drain the close handshake so the probe does not leak a buffer.
            with contextlib.suppress(OSError):
                await writer.wait_closed()
            return True
        except Exception:
            pass
        await asyncio.sleep(2.0)
    return False


async def _bridge_realtime(gw: Gateway, client: WebSocket, upstream: Any,
                           prepare_text: Callable[[str], str] | None = None) -> None:
    """Pump frames both ways. Either side ending closes the whole call."""
    async def client_to_upstream() -> None:
        while True:
            message = await client.receive()
            if message.get("type") == "websocket.disconnect":
                break
            gw.note_request("high")
            gw.last_speech_activity = time.monotonic()
            text = message.get("text")
            data = message.get("bytes")
            if text is not None:
                if prepare_text is not None:
                    text = prepare_text(text)
                await upstream.send(text)
            elif data is not None:
                await upstream.send(data)

    async def upstream_to_client() -> None:
        async for message in upstream:
            gw.note_request("high")
            gw.last_speech_activity = time.monotonic()
            if isinstance(message, str):
                await client.send_text(message)
            else:
                await client.send_bytes(message)

    tasks = [asyncio.create_task(client_to_upstream()),
             asyncio.create_task(upstream_to_client())]
    try:
        done, pending = await asyncio.wait(tasks, return_when=asyncio.FIRST_COMPLETED)
        for task in pending:
            task.cancel()
        if pending:
            await asyncio.gather(*pending, return_exceptions=True)
        for task in done:
            if task.cancelled():
                continue
            exc = task.exception()
            if exc and not isinstance(exc, (WebSocketDisconnect, ConnectionClosed)):
                LOG.warning("speech bridge leg failed: %s", exc)
    finally:
        for task in tasks:
            if not task.done():
                task.cancel()


def install_realtime(app: FastAPI, gw: Gateway,
                     resolve_ws_client: Callable[[Any], Any]) -> None:
    cfg = gw.cfg

    # -- Realtime (WebSocket) surface --------------------------------------- #
    @app.websocket("/v1/realtime")
    async def realtime(websocket: WebSocket) -> None:
        """Bridge OpenAI Realtime WebSocket to speech-to-speech, or to LFM3."""
        client = resolve_ws_client(websocket.headers)
        if client is None:
            await websocket.close(code=1008, reason="unauthorized")
            return
        # Conduit can test LFM3 on the historical endpoint simply by using a
        # client name listed in [realtime_lfm3] clients. No URL change needed.
        if cfg.lfm3_realtime_url and client.name in cfg.realtime_lfm3_clients:
            await _serve_lfm3_realtime(gw, websocket)
            return
        if not cfg.speech_url:
            await websocket.close(code=1012, reason="speech backend not configured")
            return

        gw.note_request("high")
        if gw.state != "ready" and not await gw.ensure_ready():
            await websocket.close(code=1013, reason="backend unavailable")
            return

        await gw.ensure_speech_started()
        gw.note_request("high")
        if not await _wait_for_speech(gw, cfg.speech_url, 180.0):
            await websocket.close(code=1013, reason="speech backend not ready")
            return

        gw.note_request("high")
        gw.last_speech_activity = time.monotonic()
        gw.active_requests += 1
        gw.active_speech_sessions += 1
        try:
            await websocket.accept()
            url = f"{cfg.speech_url}/v1/realtime"
            if websocket.url.query:
                url += "?" + websocket.url.query
            LOG.info("speech bridge: %s <- %s", url, websocket.client)
            try:
                async with ws_connect(url, open_timeout=30.0, max_size=8 * 1024 * 1024) as upstream:
                    await _bridge_realtime(gw, websocket, upstream)
            except (ConnectionClosed, WebSocketDisconnect):
                pass
            except Exception as exc:
                LOG.warning("speech bridge error: %s", exc)
                with contextlib.suppress(Exception):
                    await websocket.close(code=1011, reason="speech backend error")
        finally:
            now = time.monotonic()
            gw.last_real_request = now
            gw.last_high_request = now
            gw.last_speech_activity = now
            gw.active_speech_sessions = max(0, gw.active_speech_sessions - 1)
            gw.active_requests = max(0, gw.active_requests - 1)


def _lfm3_force_audio(text: str) -> str:
    """Ask LFM3 for spoken output on session.update and response.create.

    Conduit (and the old speech-to-speech server) treats the server as the
    TTS: it may omit output_modalities or set text-only. LFM3 honours the
    field literally, so a text-only request is played as silence. Force
    ["audio"] for the LFM3 bridge and log what the client asked for.
    """
    try:
        event = json.loads(text)
    except (TypeError, ValueError):
        return text
    if not isinstance(event, dict):
        return text
    kind = event.get("type")
    if kind == "session.update":
        target = event.get("session")
        if not isinstance(target, dict):
            return text
    elif kind == "response.create":
        target = event.get("response")
        if not isinstance(target, dict):
            target = {}
            event["response"] = target
    else:
        return text
    before = target.get("output_modalities")
    target["output_modalities"] = ["audio"]
    if kind == "session.update":
        LOG.info("lfm3 realtime: client session output_modalities=%r -> ['audio']", before)
    elif before != ["audio"]:
        LOG.info("lfm3 realtime: client response output_modalities=%r -> ['audio']", before)
    return json.dumps(event, ensure_ascii=False)


async def _serve_lfm3_realtime(gw: Gateway, websocket: WebSocket) -> None:
    """Shared LFM3 bridge, used by both /v1/realtime and /v1/realtime-lfm3."""
    cfg = gw.cfg
    if not cfg.lfm3_realtime_url:
        await websocket.close(code=1012, reason="lfm3 realtime backend not configured")
        return

    gw.note_request("high")
    if gw.state != "ready" and not await gw.ensure_ready():
        await websocket.close(code=1013, reason="backend unavailable")
        return

    # Never start an LFM3 session over an idle Conduit speech server;
    # stop_speech_if_running refuses while a phone call is active.
    await gw.stop_speech_if_running("lfm3 realtime")

    gw.note_request("high")
    gw.last_real_request = time.monotonic()
    gw.active_requests += 1
    try:
        await websocket.accept()
        url = (cfg.lfm3_realtime_url + "/v1/realtime?model="
               + quote(cfg.lfm3_realtime_model, safe=""))
        LOG.info("lfm3 realtime bridge: %s <- %s", url, websocket.client)
        try:
            async with ws_connect(url, open_timeout=60.0, max_size=16 * 1024 * 1024) as upstream:
                await _bridge_realtime(gw, websocket, upstream,
                                        prepare_text=_lfm3_force_audio)
        except (ConnectionClosed, WebSocketDisconnect):
            pass
        except Exception as exc:
            LOG.warning("lfm3 realtime bridge error: %s", exc)
            with contextlib.suppress(Exception):
                await websocket.close(code=1011, reason="lfm3 realtime backend error")
    finally:
        now = time.monotonic()
        gw.last_real_request = now
        gw.last_high_request = now
        gw.active_requests = max(0, gw.active_requests - 1)


def install_lfm3_realtime(app: FastAPI, gw: Gateway,
                          resolve_ws_client: Callable[[Any], Any]) -> None:
    """Explicit Realtime WebSocket for LFM3, without touching /v1/realtime."""
    @app.websocket("/v1/realtime-lfm3")
    async def realtime_lfm3(websocket: WebSocket) -> None:
        if resolve_ws_client(websocket.headers) is None:
            await websocket.close(code=1008, reason="unauthorized")
            return
        await _serve_lfm3_realtime(gw, websocket)
