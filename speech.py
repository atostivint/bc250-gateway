"""On-demand speech-to-speech server and the OpenAI Realtime bridge."""
from __future__ import annotations

import asyncio
import base64
import contextlib
import json
import logging
import math
import sys
import time
from array import array
from collections import Counter
from collections.abc import Callable
from typing import TYPE_CHECKING, Any
from urllib.parse import quote

from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from websockets.asyncio.client import connect as ws_connect
from websockets.exceptions import ConnectionClosed

from maintenance import defer_if_maintenance
from power import PowerError
from telemetry import record_auth_reject
from vad import get_vad

if TYPE_CHECKING:
    from gateway import Gateway

LOG = logging.getLogger("bc250-gateway")


async def _maintenance_closes(gw: Any, websocket: WebSocket) -> bool:
    """Refuse a Realtime socket before any wake or speech/upstream call.

    A WebSocket cannot answer HTTP 503 once upgraded; 1013 (try again later)
    is the explicit transient refusal for clients that can retry. Accept first
    so the close code and reason actually reach them.
    """
    retry_s = defer_if_maintenance(gw)
    if retry_s is None:
        return False
    reason = f"deferred by maintenance mode (retry in {retry_s}s)"
    with contextlib.suppress(Exception):
        await websocket.accept()
        await websocket.close(code=1013, reason=reason)
    return True


class SpeechMixin:
    """Starts and stops the speech backend on demand."""

    def speech_holds_card(self) -> bool:
        """True while a Realtime speech session is starting or active.

        Low-priority background work is refused and parked in that window: on
        the BC-250 the speech server's TTS model lives in llama-swap's `audio`
        group, and one opportunistic chat request would swap it back out to the
        `pack` group, starving or timing out the call's TTS warmup.
        """
        return bool(
            getattr(self, "speech_holds", 0)
            or getattr(self, "active_speech_sessions", 0)
            or getattr(self, "pending_speech_sessions", 0)
        )

    async def preempt_background_for_speech(self) -> bool:
        """Preempt models held by low-priority work for a call.

        llama-swap's POST /api/models/pause unloads every model and refuses
        inference while paused, so in-flight low generations end with HTTP 503
        and are never re-queued. A bare unload was not enough: llama-swap
        restarted the chat model for a request that was still waiting, which
        kept the call's TTS model out. Resume right after (the call's own TTS
        load then finds an empty card; low work stays refused at the gateway
        for the whole Realtime session). Skipped while any high-priority
        request is running or waiting: a live call preempts background work,
        never an interactive request. Fail-open: a refused or failed pause
        falls back to the normal swap wait.
        """
        sched = getattr(self, "sched", None)
        if sched is None or not getattr(sched, "enabled", False):
            return False
        try:
            snap = sched.snapshot()
            if snap.get("running_high") or snap.get("waiting_high"):
                return False
        except Exception:  # noqa: BLE001 - fail-open
            return False
        base = str(getattr(getattr(self, "cfg", None), "backend_url", "") or "").rstrip("/")
        if not base:
            return False
        try:
            r = await self._client.post(base + "/api/models/pause", timeout=5.0)
        except Exception as exc:  # noqa: BLE001 - fail-open
            LOG.debug("speech preempt pause failed: %s", exc)
            return False
        if not (200 <= r.status_code < 300):
            LOG.debug("speech preempt pause answered %s", r.status_code)
            return False
        # Resume even if this handler is cancelled while the call unwinds.
        resume = asyncio.create_task(self._resume_models(base))
        try:
            ok = await asyncio.shield(resume)
        except asyncio.CancelledError:
            raise
        if ok:
            LOG.info("speech session: llama-swap paused/resumed to preempt background work")
        else:
            LOG.warning("speech preempt: llama-swap was paused but resume failed")
        return ok

    async def _resume_models(self, base: str) -> bool:
        for attempt in range(3):
            try:
                rr = await self._client.post(base + "/api/models/resume", timeout=5.0)
                if 200 <= rr.status_code < 300:
                    return True
                LOG.debug("speech preempt resume answered %s", rr.status_code)
            except Exception as exc:  # noqa: BLE001 - fail-open
                LOG.debug("speech preempt resume failed: %s", exc)
            if attempt < 2:
                await asyncio.sleep(0.2)
        return False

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
        if (not self.cfg.speech_stop_command
                or self.active_speech_sessions > 0
                or getattr(self, "pending_speech_sessions", 0) > 0):
            return False
        # Nothing to stop: never spawn the stop command just to no-op.
        if not self.speech_running:
            return False
        async with self._speech_lock:
            if (not self.speech_running or self.active_speech_sessions > 0
                    or getattr(self, "pending_speech_sessions", 0) > 0):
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


# Speech readiness poll: fast enough to cut the cold-start wait, with a light
# bounded backoff after 10 s so a server that never comes up is not hammered.
SPEECH_POLL_S = 0.25
SPEECH_BACKOFF_AFTER_S = 10.0
SPEECH_BACKOFF_STEP_S = 10.0
SPEECH_POLL_MAX_S = 1.0

# How long the bridge waits for the speech server to listen. A call that
# arrives while the card is awake may sit behind in-flight low-priority
# generations (measured up to ~260 s) before llama-swap can swap to the audio
# group; the speech server's own TTS warmup allows 300 s, so the bridge must
# not give up at 180 s and drop a call that is about to come up.
SPEECH_READY_TIMEOUT_S = 300.0


def _speech_poll_delay(elapsed_s: float) -> float:
    """Seconds to sleep between two speech probes after `elapsed_s` seconds.

    0.25 s for the first 10 s, then doubling (0.5 s, 1 s) capped at 1 s.
    """
    if elapsed_s < SPEECH_BACKOFF_AFTER_S:
        return SPEECH_POLL_S
    steps = int((elapsed_s - SPEECH_BACKOFF_AFTER_S) // SPEECH_BACKOFF_STEP_S)
    return min(SPEECH_POLL_MAX_S, SPEECH_POLL_S * (2 ** (steps + 1)))


async def _wait_for_speech(gw: Gateway, url: str, timeout: float) -> bool:
    """Poll the speech server TCP port until it accepts connections or times out."""
    host, port = _speech_endpoint(url)
    started = time.monotonic()
    deadline = started + timeout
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
        now = time.monotonic()
        if now >= deadline:
            break
        delay = _speech_poll_delay(now - started)
        await asyncio.sleep(min(delay, max(0.0, deadline - now)))
    return False


async def _bridge_realtime(gw: Gateway, client: WebSocket, upstream: Any) -> None:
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
            record_auth_reject(method="WEBSOCKET", path="v1/realtime", status=1008)
            await websocket.close(code=1008, reason="unauthorized")
            return
        if await _maintenance_closes(gw, websocket):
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
        gw.active_requests += 1
        # From here on the card belongs to the call: low-priority work is
        # refused or parked so it cannot switch llama-swap away from the
        # audio group the speech server needs (TTS warmup included).
        gw.speech_holds += 1
        gw.pending_speech_sessions += 1
        speech_session = False
        try:
            # Accept before the cold start: Conduit's relay gives up when the
            # WebSocket handshake itself takes more than a few seconds. Holding
            # an accepted socket lets the client wait while ensure_ready() wakes
            # the card and starts the speech server.
            await websocket.accept()
            if gw.state != "ready":
                LOG.info("speech bridge: holding %s during cold start", websocket.client)
                # Non-warmable wake: a speech session must never create a chat
                # model warmup, not even briefly (snapshot stays skipped).
                if not await gw.ensure_ready(warmup=False):
                    await websocket.close(code=1013, reason="backend unavailable")
                    return

            # A live speech session preempts a warmup already in flight from an
            # earlier untargeted wake: loading a chat model now would fight the
            # speech server for VRAM.
            warmup = getattr(gw, "warmup", None)
            if warmup is not None:
                warmup.on_request(None, "high")
            await gw.preempt_background_for_speech()
            await gw.ensure_speech_started()
            gw.note_request("high")
            if not await _wait_for_speech(gw, cfg.speech_url, SPEECH_READY_TIMEOUT_S):
                await websocket.close(code=1013, reason="speech backend not ready")
                return

            gw.note_request("high")
            gw.last_speech_activity = time.monotonic()
            gw.pending_speech_sessions = max(0, gw.pending_speech_sessions - 1)
            gw.active_speech_sessions += 1
            speech_session = True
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
            if speech_session:
                gw.active_speech_sessions = max(0, gw.active_speech_sessions - 1)
            else:
                gw.pending_speech_sessions = max(0, gw.pending_speech_sessions - 1)
            gw.speech_holds = max(0, gw.speech_holds - 1)
            sched = getattr(gw, "sched", None)
            if sched is not None:
                sched.dispatch()
            now = time.monotonic()
            gw.last_real_request = now
            gw.last_high_request = now
            gw.last_speech_activity = now
            gw.active_requests = max(0, gw.active_requests - 1)


class _Lfm3State:
    """Per-session Realtime protocol shim for llama.cpp / LFM3.

    llama.cpp b13077 advertises turn_detection=null and never commits audio
    by itself, while Conduit expects server VAD and server-side TTS. This
    state forces spoken output, emulates silence-triggered commits, and
    keeps the client's requested turn_detection in session.* events.
    """

    SPEECH_RMS = 600.0
    SPEECH_PROB_THRESHOLD = 0.5
    MIN_SPEECH_S = 0.15
    MIN_UTTERANCE_S = 0.25
    SILENCE_S = 0.55

    def __init__(self, vad: Any = None, use_default_vad: bool = True) -> None:
        self.turn_detection: Any = {"type": "server_vad"}
        self.sample_rate = 16000
        self.speaking = False
        self.speech_s = 0.0
        self.silence_s = 0.0
        self.awaiting = False
        self.last_speech_s = 0.0
        self.last_silence_s = 0.0
        self.client_counts: Counter[str] = Counter()
        self.upstream_counts: Counter[str] = Counter()
        self.audio_bytes = 0
        self.errors = 0
        self._vad = vad if vad is not None else (get_vad() if use_default_vad else None)
        self._vad_failed = False

    def _vad_frames(self, raw: bytes) -> list[tuple[float, float]]:
        """Return (duration_s, speech_probability) frames from PCM16 bytes."""
        if self._vad is not None:
            try:
                return self._vad.feed_int16(raw, self.sample_rate)
            except Exception as exc:
                if not self._vad_failed:
                    LOG.warning("lfm3 realtime: VAD frame failed, using RMS: %s", exc)
                    self._vad_failed = True
                self._vad = None
        frames: list[tuple[float, float]] = []
        for offset in range(0, len(raw), 1024):  # 512 samples at 16-bit
            segment = raw[offset:offset + 1024]
            samples_n = len(segment) // 2
            if samples_n < 16:
                continue
            samples = array("h")
            samples.frombytes(segment[:samples_n * 2])
            if sys.byteorder != "little":
                samples.byteswap()
            rms = math.sqrt(sum(s * s for s in samples) / samples_n)
            frames.append((samples_n / float(self.sample_rate),
                           1.0 if rms >= self.SPEECH_RMS else 0.0))
        return frames

    def _feed_audio(self, audio_b64: str) -> bool:
        """Track speech/silence; return True when the utterance should commit."""
        if self.awaiting:
            return False
        try:
            raw = base64.b64decode(audio_b64)
        except Exception:
            return False
        for duration, probability in self._vad_frames(raw):
            if probability >= self.SPEECH_PROB_THRESHOLD:
                self.silence_s = 0.0
                self.speech_s += duration
                if self.speech_s >= self.MIN_SPEECH_S:
                    self.speaking = True
                continue
            if self.speaking:
                self.silence_s += duration
                if self.silence_s >= self.SILENCE_S:
                    if self.speech_s >= self.MIN_UTTERANCE_S:
                        self.last_speech_s = self.speech_s
                        self.last_silence_s = self.silence_s
                        self.speaking = False
                        self.speech_s = 0.0
                        self.silence_s = 0.0
                        self.awaiting = True
                        return True
                    self.speaking = False
                    self.speech_s = 0.0
                    self.silence_s = 0.0
            else:
                self.speech_s = 0.0
                self.silence_s = 0.0
        return False

    def prepare_client_text(self, text: str) -> tuple[str, list[str]]:
        try:
            event = json.loads(text)
        except (TypeError, ValueError):
            return text, []
        if not isinstance(event, dict):
            return text, []
        kind = event.get("type")
        self.client_counts[str(kind)] += 1
        if kind == "session.update":
            session = event.get("session")
            if not isinstance(session, dict):
                return text, []
            audio = session.get("audio") if isinstance(session.get("audio"), dict) else {}
            inp = audio.get("input") if isinstance(audio.get("input"), dict) else {}
            fmt = inp.get("format") if isinstance(inp.get("format"), dict) else {}
            if isinstance(fmt.get("rate"), int):
                self.sample_rate = max(8000, fmt["rate"])
            if "turn_detection" in inp:
                self.turn_detection = inp.get("turn_detection")
            before = session.get("output_modalities")
            session["output_modalities"] = ["text", "audio"]
            LOG.info(
                "lfm3 realtime: client session output_modalities=%r -> ['text', 'audio'] "
                "turn_detection=%s input_rate=%s instructions_chars=%d",
                before, json.dumps(self.turn_detection), self.sample_rate,
                len(session.get("instructions") or ""))
            return json.dumps(event, ensure_ascii=False), []
        if kind == "response.create":
            target = event.get("response")
            if not isinstance(target, dict):
                target = {}
                event["response"] = target
            before = target.get("output_modalities")
            target["output_modalities"] = ["text", "audio"]
            self.awaiting = True
            self.speaking = False
            self.speech_s = 0.0
            self.silence_s = 0.0
            if before != ["text", "audio"]:
                LOG.info("lfm3 realtime: client response output_modalities=%r -> ['text', 'audio']", before)
            return json.dumps(event, ensure_ascii=False), []
        if kind == "input_audio_buffer.commit":
            self.speaking = False
            self.speech_s = 0.0
            self.silence_s = 0.0
            return text, []
        if kind == "input_audio_buffer.append":
            audio = event.get("audio")
            follow: list[str] = []
            if isinstance(audio, str) and self._feed_audio(audio):
                LOG.info("lfm3 realtime: auto-commit after %.2fs speech + %.2fs silence",
                         self.last_speech_s, self.last_silence_s)
                follow.append(json.dumps({"type": "input_audio_buffer.commit"}))
                follow.append(json.dumps({
                    "type": "response.create",
                    "response": {"output_modalities": ["text", "audio"]}}))
            return text, follow
        return text, []

    def prepare_upstream_text(self, text: str) -> str:
        try:
            event = json.loads(text)
        except (TypeError, ValueError):
            return text
        if not isinstance(event, dict):
            return text
        kind = event.get("type")
        self.upstream_counts[str(kind)] += 1
        if kind == "error":
            self.errors += 1
            self.awaiting = False
            LOG.warning("lfm3 realtime upstream error: %s",
                        json.dumps(event, ensure_ascii=False)[:500])
        elif kind == "response.done":
            self.awaiting = False
        elif kind == "response.output_audio.delta":
            delta = event.get("delta")
            if isinstance(delta, str):
                with contextlib.suppress(Exception):
                    self.audio_bytes += len(base64.b64decode(delta))
        if kind in ("session.created", "session.updated"):
            session = event.get("session")
            if isinstance(session, dict) and self.turn_detection is not None:
                audio = session.get("audio")
                if not isinstance(audio, dict):
                    audio = {}
                    session["audio"] = audio
                inp = audio.get("input")
                if not isinstance(inp, dict):
                    inp = {}
                    audio["input"] = inp
                inp["turn_detection"] = self.turn_detection
                if kind == "session.updated":
                    LOG.info("lfm3 realtime: %s -> turn_detection=%s", kind,
                             json.dumps(self.turn_detection))
                return json.dumps(event, ensure_ascii=False)
        return text

    def summary(self) -> dict[str, Any]:
        return {
            "vad": getattr(self._vad, "name", "rms") if self._vad is not None else "rms",
            "client_events": dict(self.client_counts),
            "upstream_events": dict(self.upstream_counts),
            "audio_bytes": self.audio_bytes,
            "errors": self.errors,
        }


async def _bridge_lfm3(gw: Gateway, client: WebSocket, upstream: Any) -> None:
    """LFM3 bridge with audio-output forcing and gateway-side server VAD."""
    state = _Lfm3State()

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
                rewritten, follow = state.prepare_client_text(text)
                await upstream.send(rewritten)
                for item in follow:
                    await upstream.send(item)
            elif data is not None:
                await upstream.send(data)

    async def upstream_to_client() -> None:
        async for message in upstream:
            gw.note_request("high")
            gw.last_speech_activity = time.monotonic()
            if isinstance(message, str):
                await client.send_text(state.prepare_upstream_text(message))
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
                LOG.warning("lfm3 realtime bridge leg failed: %s", exc)
    finally:
        for task in tasks:
            if not task.done():
                task.cancel()
        LOG.info("lfm3 realtime closed: %s",
                 json.dumps(state.summary(), ensure_ascii=False))


async def _serve_lfm3_realtime(gw: Gateway, websocket: WebSocket) -> None:
    """Shared LFM3 bridge, used by both /v1/realtime and /v1/realtime-lfm3."""
    cfg = gw.cfg
    if not cfg.lfm3_realtime_url:
        await websocket.close(code=1012, reason="lfm3 realtime backend not configured")
        return

    gw.note_request("high")
    gw.active_requests += 1
    # Same reservation as the speech bridge: an LFM3 Realtime call lives in
    # llama-swap's audio group and must not be evicted by background chat work.
    gw.speech_holds += 1
    try:
        # Accept immediately, as on the speech bridge: a cold start must not
        # hold the WebSocket handshake past the client's connect timeout.
        await websocket.accept()
        if gw.state != "ready":
            LOG.info("lfm3 realtime: holding %s during cold start", websocket.client)
            # Non-warmable wake: a Realtime session must never create a chat
            # model warmup, not even briefly (snapshot stays skipped).
            if not await gw.ensure_ready(warmup=False):
                await websocket.close(code=1013, reason="backend unavailable")
                return

        # A live realtime session preempts a warmup already in flight from an
        # earlier untargeted wake.
        warmup = getattr(gw, "warmup", None)
        if warmup is not None:
            warmup.on_request(None, "high")

        await gw.preempt_background_for_speech()

        # Never start an LFM3 session over an idle Conduit speech server;
        # stop_speech_if_running refuses while a phone call is active.
        await gw.stop_speech_if_running("lfm3 realtime")

        gw.note_request("high")
        gw.last_real_request = time.monotonic()
        url = (cfg.lfm3_realtime_url + "/v1/realtime?model="
               + quote(cfg.lfm3_realtime_model, safe=""))
        LOG.info("lfm3 realtime bridge: %s <- %s", url, websocket.client)
        try:
            async with ws_connect(url, open_timeout=60.0, max_size=16 * 1024 * 1024) as upstream:
                await _bridge_lfm3(gw, websocket, upstream)
        except (ConnectionClosed, WebSocketDisconnect):
            pass
        except Exception as exc:
            LOG.warning("lfm3 realtime bridge error: %s", exc)
            with contextlib.suppress(Exception):
                await websocket.close(code=1011, reason="lfm3 realtime backend error")
    finally:
        gw.speech_holds = max(0, gw.speech_holds - 1)
        sched = getattr(gw, "sched", None)
        if sched is not None:
            sched.dispatch()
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
            record_auth_reject(method="WEBSOCKET", path="v1/realtime-lfm3", status=1008)
            await websocket.close(code=1008, reason="unauthorized")
            return
        if await _maintenance_closes(gw, websocket):
            return
        await _serve_lfm3_realtime(gw, websocket)
