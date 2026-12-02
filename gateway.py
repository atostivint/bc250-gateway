#!/usr/bin/env python3
"""bc250-gateway — OpenAI-compatible cold-start gateway for a powered-off LLM node.

Sits in front of the BC-250 llama-server / llama-swap router on an always-on host:

  * request arrives -> wake the machine (smart plug on), poll until healthy,
    then stream the request through untouched;
  * stream=true requests get SSE keep-alive comments while the machine boots or
    while parked in the admission queue, so client read timeouts are not tripped;
  * /v1/models is answered from a disk cache while the node sleeps, so polling
    a model list never wakes it;
  * after a configurable idle period with no real traffic, power the machine
    down gracefully, then cut the plug (order matters: never cut a live OS —
    and the plug only goes off once the backend has been unreachable for a
    grace period, so the kernel can finish flushing and unmounting disks).

The idle detector lives here, not on the node: the gateway sees every real
request. Fail-safe direction is deliberate -- if this process dies, the node
simply stays awake (money, not data).
"""

from __future__ import annotations

import asyncio
import json
import logging
import math
import os
import signal
import sys
import time
import tomllib
from collections import deque
from datetime import datetime
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import httpx
import uvicorn
import websockets
from websockets.asyncio.client import connect as ws_connect
from websockets.exceptions import ConnectionClosed
from fastapi import FastAPI, Request, WebSocket, WebSocketDisconnect
from fastapi.responses import JSONResponse, Response, StreamingResponse

from batch_api import BatchManager, install as install_batch_api

LOG = logging.getLogger("bc250-gateway")

HOP_HEADERS = {
    "connection",
    "keep-alive",
    "proxy-authenticate",
    "proxy-authorization",
    "te",
    "trailers",
    "transfer-encoding",
    "upgrade",
    "content-length",
    "host",
}


# --------------------------------------------------------------------------- #
# config
# --------------------------------------------------------------------------- #
@dataclass(frozen=True)
class Client:
    """One API key and the priority it carries.

    The key is a credential: it is never logged and never echoed back, including
    in /admin/status. `repr=False` keeps it out of the generated repr too -- one
    stray `LOG.info("%s", client)` is all it would take otherwise.
    """

    name: str
    key: str = field(default="", repr=False)
    priority: str = "high"


LEGACY_CLIENT = Client(name="legacy", priority="high")
ANONYMOUS_CLIENT = Client(name="anonymous", priority="high")


def _parse_night_hours(raw: Any) -> tuple[int, int] | None:
    if not isinstance(raw, (list, tuple)) or len(raw) != 2:
        return None
    try:
        start = int(raw[0])
        end = int(raw[1])
    except (TypeError, ValueError):
        return None
    if not (0 <= start <= 23 and 0 <= end <= 23):
        return None
    return (start, end)


def _parse_time_windows(raw: Any) -> list[tuple[int, int]]:
    """Parse ["HH:MM-HH:MM", ...] into (start_minute, end_minute) in [0, 1440).

    A window with start > end wraps around midnight ("22:00-06:00"). Malformed
    entries are ignored instead of raising: one typo in a config must never take
    the gateway down, and an empty list keeps the old always-open behaviour.
    """
    windows: list[tuple[int, int]] = []
    if not isinstance(raw, (list, tuple)):
        return windows
    for item in raw:
        if not isinstance(item, str):
            continue
        parts = item.split("-")
        if len(parts) != 2:
            continue
        bounds: list[int] = []
        for part in parts:
            bits = [bit.strip() for bit in part.split(":")]
            if len(bits) != 2:
                break
            if not all(len(bit) == 2 and bit.isdigit() for bit in bits):
                break
            hour = int(bits[0])
            minute = int(bits[1])
            if not (0 <= hour <= 23 and 0 <= minute <= 59):
                break
            bounds.append(hour * 60 + minute)
        if len(bounds) != 2:
            continue
        windows.append((bounds[0], bounds[1]))
    return windows


def is_in_time_windows(minute_of_day: int, windows: list[tuple[int, int]]) -> bool:
    """True when the minute is inside a window.

    Half-open by design: the start minute is included, the end minute is not,
    which is what makes "06:00-07:00" mean sixty minutes and nothing more. A
    zero-length window is empty, not "all day": an unrestricted schedule is an
    empty list.
    """
    minute = int(minute_of_day) % 1440
    for start, end in windows:
        if start == end:
            continue
        if start < end:
            if start <= minute < end:
                return True
        elif minute >= start or minute < end:
            return True
    return False


def seconds_until_next_window(now_dt: datetime, windows: list[tuple[int, int]]) -> int:
    """Whole seconds until the next window opens; never below 1.

    With no usable window the answer is a neutral 60 s rather than an unbounded
    sleep, so a caller that retries re-reads the schedule soon after.
    """
    now_s = (
        now_dt.hour * 3600 + now_dt.minute * 60 + now_dt.second
        + now_dt.microsecond / 1_000_000
    )
    best: float | None = None
    for start, _end in windows:
        if start == _end:
            continue
        delta = (start * 60 - now_s) % 86400.0
        if delta == 0.0:
            delta = 86400.0
        if best is None or delta < best:
            best = delta
    if best is None:
        return 60
    return max(1, int(math.ceil(best)))


@dataclass
class Config:
    listen: str = "127.0.0.1"
    port: int = 8100
    api_key: str = ""

    # Identite = une cle dediee par client (voir [[gateway.clients]]). Absent =
    # aucune priorite : tout le monde est relaye a egalite, comme avant.
    clients: list[Client] = field(default_factory=list)

    # File admission tenue par la passerelle (voir [queue]) :
    backend_slots: int = 0        # 0 = pas de file du tout
    low_slots: int = 1
    park_timeout: float = 120.0
    low_can_wake: bool = True
    low_models: set[str] = field(default_factory=set)

    # Hors-pointe et batch (voir [queue] low_*) : la priorite basse n'entre
    # qu'en fenetre horaire, quand la carte est deja eveillee (opportuniste),
    # ou pendant une fenetre de batch. Vide = toujours ouvert (compatibilite).
    low_allowed_hours: list[tuple[int, int]] = field(default_factory=list)
    low_allow_when_awake: bool = True
    low_ha_url: str = ""
    low_ha_entity: str = ""
    low_ha_token_env: str = "HA_TOKEN"
    low_ha_allowed_states: set[str] = field(default_factory=lambda: {"on"})
    low_ha_cache_s: float = 60.0
    low_batch_delay_s: float = 0.0
    low_batch_window_s: float = 0.0
    low_batch_interval_s: float = 0.0

    backend_url: str = "http://127.0.0.1:8080"
    # Realtime (WebSocket) backend: the speech-to-speech server. Empty disables
    # the /v1/realtime route. http(s) is normalised to ws(s).
    speech_url: str = ""
    speech_start_command: list[str] = field(default_factory=list)
    speech_stop_command: list[str] = field(default_factory=list)
    speech_command_timeout: float = 30.0
    speech_idle_timeout: float = 300.0
    speech_stop_for_models: set[str] = field(default_factory=set)

    health_path: str = "/health"
    health_timeout: float = 3.0
    wake_timeout: float = 180.0
    poll_interval: float = 2.0
    models_cache: str = "/var/lib/bc250-gateway/models.json"
    # Batch API OpenAI-compatible (POST /v1/files, /v1/batches). Opt-in.
    batch_enabled: bool = False
    batch_state_dir: str = ""
    batch_adapter_wait_s: float = 0.5
    batch_adapter_max_group: int = 16

    # Raisonnement des modeles qui le font par defaut. Un client qui envoie
    # deja le champ garde toujours la main. Voir apply_reasoning_defaults().
    reasoning_chat_template_disable: set[str] = field(default_factory=set)
    reasoning_effort_disable: set[str] = field(default_factory=set)

    wake_command: list[str] = field(default_factory=list)
    wake_command_timeout: float = 60.0
    cycle_after_failures: int = 2
    post_wake_check_command: list[str] = field(default_factory=list)
    post_wake_check_timeout: float = 15.0

    shutdown_enabled: bool = True
    idle_timeout: float = 1800.0
    low_idle_timeout: float = 0.0
    night_idle_timeout: float = 0.0
    night_hours: tuple[int, int] | None = None
    min_uptime: float = 300.0
    poweroff_command: list[str] = field(default_factory=list)
    plug_off_command: list[str] = field(default_factory=list)
    pre_sleep_command: list[str] = field(default_factory=list)
    pre_sleep_timeout: float = 20.0
    down_timeout: float = 120.0
    plug_off_grace: float = 90.0
    cycle_delay: float = 8.0

    keepawake_file: str = "/var/lib/bc250-gateway/keep-awake"
    monitor_interval: float = 15.0

    @classmethod
    def load(cls, path: str) -> "Config":
        raw = tomllib.loads(Path(path).read_text(encoding="utf-8"))
        c = cls()
        g = raw.get("gateway", {})
        c.listen = g.get("listen", c.listen)
        c.port = int(g.get("port", c.port))
        c.api_key = g.get("api_key", c.api_key)

        c.clients = []
        for i, item in enumerate(g.get("clients", []), 1):
            name = str(item.get("name") or f"client-{i}")
            key = str(item.get("key", ""))
            if not key:
                LOG.warning("gateway.clients[%d] (%s) has no key: entry inert, "
                            "never used for authentication", i, name)
            c.clients.append(Client(
                name=name,
                key=key,
                priority="low" if str(item.get("priority", "high")).lower() == "low" else "high",
            ))

        q = raw.get("queue", {})
        c.backend_slots = max(0, int(q.get("backend_slots", c.backend_slots)))
        c.low_slots = max(1, int(q.get("low_slots", c.low_slots)))
        c.park_timeout = max(0.0, float(q.get("park_timeout", c.park_timeout)))
        c.low_can_wake = bool(q.get("low_can_wake", c.low_can_wake))
        c.low_models = set(q.get("low_models", []))

        c.low_allowed_hours = _parse_time_windows(q.get("low_allowed_hours", []))
        c.low_allow_when_awake = bool(q.get("low_allow_when_awake", c.low_allow_when_awake))
        c.low_ha_url = str(q.get("low_ha_url", c.low_ha_url) or "").rstrip("/")
        c.low_ha_entity = str(q.get("low_ha_entity", c.low_ha_entity) or "").strip()
        c.low_ha_token_env = str(
            q.get("low_ha_token_env", c.low_ha_token_env) or "HA_TOKEN").strip() or "HA_TOKEN"
        states_raw = q.get("low_ha_allowed_states", c.low_ha_allowed_states)
        if isinstance(states_raw, str):
            states_raw = [states_raw]
        c.low_ha_allowed_states = {
            str(s).strip().lower() for s in states_raw
        } or {"on"}
        c.low_ha_cache_s = max(0.0, float(q.get("low_ha_cache_s", c.low_ha_cache_s)))
        c.low_batch_delay_s = max(0.0, float(q.get("low_batch_delay_s", c.low_batch_delay_s)))
        c.low_batch_window_s = max(0.0, float(q.get("low_batch_window_s", c.low_batch_window_s)))
        c.low_batch_interval_s = max(
            0.0, float(q.get("low_batch_interval_s", c.low_batch_interval_s)))

        b = raw.get("backend", {})
        c.backend_url = b.get("base_url", c.backend_url).rstrip("/")
        c.health_path = b.get("health_path", c.health_path)
        c.health_timeout = float(b.get("health_timeout", c.health_timeout))
        c.wake_timeout = float(b.get("wake_timeout", c.wake_timeout))
        c.poll_interval = float(b.get("poll_interval", c.poll_interval))
        c.models_cache = b.get("models_cache", c.models_cache)

        ba = raw.get("batch", {})
        c.batch_enabled = bool(ba.get("enabled", c.batch_enabled))
        c.batch_state_dir = str(ba.get("state_dir", c.batch_state_dir) or "")
        c.batch_adapter_wait_s = max(0.0, float(ba.get("adapter_wait_s", c.batch_adapter_wait_s)))
        c.batch_adapter_max_group = max(1, int(ba.get("adapter_max_group", c.batch_adapter_max_group)))

        r = raw.get("reasoning_defaults", {})
        c.reasoning_chat_template_disable = set(r.get("chat_template_disable", []))
        c.reasoning_effort_disable = set(r.get("reasoning_effort_disable", []))

        sp = raw.get("speech", {})
        c.speech_url = str(sp.get("base_url", c.speech_url) or "").rstrip("/")
        if c.speech_url.startswith("http://"):
            c.speech_url = "ws://" + c.speech_url[len("http://"):]
        elif c.speech_url.startswith("https://"):
            c.speech_url = "wss://" + c.speech_url[len("https://"):]
        c.speech_start_command = list(sp.get("start_command", []))
        c.speech_stop_command = list(sp.get("stop_command", []))
        c.speech_command_timeout = float(sp.get("command_timeout", c.speech_command_timeout))
        c.speech_idle_timeout = max(0.0, float(sp.get("idle_timeout", c.speech_idle_timeout)))
        c.speech_stop_for_models = set(sp.get("stop_for_models", []))

        w = raw.get("wake", {})
        c.wake_command = list(w.get("command", []))
        c.wake_command_timeout = float(w.get("timeout", c.wake_command_timeout))
        c.cycle_after_failures = max(1, int(w.get("cycle_after_failures", c.cycle_after_failures)))
        c.post_wake_check_command = list(w.get("post_wake_check_command", []))
        c.post_wake_check_timeout = float(w.get("post_wake_check_timeout", c.post_wake_check_timeout))

        s = raw.get("shutdown", {})
        c.shutdown_enabled = bool(s.get("enabled", c.shutdown_enabled))
        c.idle_timeout = float(s.get("idle_timeout", c.idle_timeout))
        c.low_idle_timeout = max(0.0, float(s.get("low_idle_timeout", c.low_idle_timeout)))
        c.night_idle_timeout = max(0.0, float(s.get("night_idle_timeout", c.night_idle_timeout)))
        c.night_hours = _parse_night_hours(s.get("night_hours"))
        c.min_uptime = float(s.get("min_uptime", c.min_uptime))
        c.poweroff_command = list(s.get("poweroff_command", []))
        c.plug_off_command = list(s.get("plug_off_command", []))
        c.pre_sleep_command = list(s.get("pre_sleep_command", []))
        c.pre_sleep_timeout = float(s.get("pre_sleep_timeout", c.pre_sleep_timeout))
        c.down_timeout = float(s.get("down_timeout", c.down_timeout))
        c.plug_off_grace = max(0.0, float(s.get("plug_off_grace", c.plug_off_grace)))
        c.cycle_delay = float(s.get("cycle_delay", c.cycle_delay))

        k = raw.get("keepawake", {})
        c.keepawake_file = k.get("flag_file", c.keepawake_file)
        c.monitor_interval = float(b.get("monitor_interval", c.monitor_interval))
        return c


def apply_reasoning_defaults(cfg: Config, path: str, payload: Any) -> bool:
    """Inject a model-specific reasoning default into a chat-completions body.

    Explicit client fields always win. Returns True when the body changed so the
    caller can re-serialize it before forwarding.
    """
    if path != "v1/chat/completions" or not isinstance(payload, dict):
        return False
    model = payload.get("model")
    if not isinstance(model, str):
        return False
    changed = False
    if model in cfg.reasoning_chat_template_disable:
        ctk = payload.get("chat_template_kwargs")
        if ctk is None:
            payload["chat_template_kwargs"] = {"enable_thinking": False}
            changed = True
        elif isinstance(ctk, dict) and "enable_thinking" not in ctk:
            ctk["enable_thinking"] = False
            changed = True
    if model in cfg.reasoning_effort_disable and "reasoning_effort" not in payload:
        payload["reasoning_effort"] = "disabled"
        changed = True
    if changed:
        LOG.info("reasoning default injected for model %s", model)
    return changed


# --------------------------------------------------------------------------- #
# admission queue
# --------------------------------------------------------------------------- #
class QueueTimeout(RuntimeError):
    """A low-priority request waited longer than queue.park_timeout."""


class Ticket:
    """One admission. `release()` is idempotent and must be called exactly once."""

    __slots__ = ("scheduler", "priority", "future", "granted", "slot", "_released")

    def __init__(self, scheduler: "Scheduler", priority: str) -> None:
        self.scheduler = scheduler
        self.priority = priority
        self.future: asyncio.Future[bool] | None = None
        self.granted = False
        self.slot = False
        self._released = False

    def release(self) -> None:
        if self._released:
            return
        self._released = True
        if not self.slot:
            return
        sched = self.scheduler
        sched.running[self.priority] = max(0, sched.running[self.priority] - 1)
        sched.dispatch()


class Scheduler:
    """Gateway-owned admission queue: strict priority, FIFO inside a class."""

    def __init__(self, slot_limit: int, low_slots: int, park_timeout: float) -> None:
        self.slot_limit = max(0, slot_limit)
        self.low_slots = max(1, low_slots)
        self.park_timeout = max(0.0, park_timeout)
        self.waiting: dict[str, deque[Ticket]] = {"high": deque(), "low": deque()}
        self.running: dict[str, int] = {"high": 0, "low": 0}
        self._lock = asyncio.Lock()

    @property
    def enabled(self) -> bool:
        return self.slot_limit > 0

    def snapshot(self) -> dict[str, int]:
        return {
            "slot_limit": self.slot_limit,
            "low_slots": self.low_slots,
            "waiting_high": len(self.waiting["high"]),
            "waiting_low": len(self.waiting["low"]),
            "running_high": self.running["high"],
            "running_low": self.running["low"],
        }

    async def acquire(self, priority: str) -> Ticket:
        """Wait for a slot. Raises QueueTimeout (low only) or CancelledError."""
        if not self.enabled:
            ticket = Ticket(self, priority)
            ticket.granted = True
            return ticket

        ticket = Ticket(self, priority)
        ticket.future = asyncio.get_running_loop().create_future()
        async with self._lock:
            self.waiting[priority].append(ticket)
            self.dispatch()
        try:
            if priority == "low" and self.park_timeout > 0:
                await asyncio.wait_for(ticket.future, self.park_timeout)
            else:
                await ticket.future
        except asyncio.TimeoutError:
            self.drop(ticket)
            raise QueueTimeout(
                f"no backend slot within {self.park_timeout:g}s for a {priority}-priority request"
            ) from None
        except BaseException:
            self.drop(ticket)
            raise
        return ticket

    def drop(self, ticket: Ticket) -> None:
        """Forget a ticket that will never be used, so it can never be granted."""
        if ticket.granted:
            ticket.release()
            return
        try:
            self.waiting[ticket.priority].remove(ticket)
        except ValueError:
            return
        self.dispatch()

    def _admissible(self, priority: str) -> bool:
        if self.running["high"] + self.running["low"] >= self.slot_limit:
            return False
        if priority == "low":
            return not self.waiting["high"] and self.running["low"] < self.low_slots
        return True

    def dispatch(self) -> None:
        """Grant every slot that can be granted right now."""
        while True:
            for priority in ("high", "low"):
                if not self.waiting[priority] or not self._admissible(priority):
                    continue
                ticket = self.waiting[priority].popleft()
                if ticket.future is not None and ticket.future.done():
                    break
                ticket.granted = True
                self.running[priority] += 1
                ticket.slot = True
                if ticket.future is not None:
                    ticket.future.set_result(True)
                break
            else:
                return


# --------------------------------------------------------------------------- #
# backend lifecycle
# --------------------------------------------------------------------------- #
class PowerError(RuntimeError):
    pass


class Gateway:
    """Sleep/wake state machine + request accounting."""

    def __init__(self, cfg: Config) -> None:
        self.cfg = cfg
        self.state = "asleep"          # asleep | waking | ready | sleeping
        self.ready_since = 0.0
        self.last_real_request = 0.0
        self.last_high_request = 0.0
        self.last_low_request = 0.0
        self.active_requests = 0
        self.active_speech_sessions = 0
        self.speech_running = False
        self.last_speech_activity = 0.0
        self.last_wake_at = 0.0
        self.last_wake_duration_s = 0.0
        self.last_plug_off_at = 0.0
        self.wakes = 0
        self.sleeps = 0
        self.consecutive_wake_failures = 0
        self.unknown_model_rejects = 0
        self.no_wake_rejects = 0
        self.low_deferred_rejects = 0
        self.requests_by_priority: dict[str, int] = {"high": 0, "low": 0}

        # Planification hors-pointe : override admin (None = automatique), debut
        # du hors-pointe courant (monotonic), et fin du forcage de batch.
        self.off_peak_override: bool | None = None
        self.low_batch_forced_until = 0.0
        self.off_peak_entered_at: float | None = None
        self._ha_off_peak_val: bool | None = None
        self._ha_off_peak_at: float | None = None
        self.post_wake_warning = ""
        self.asleep_ticks = 0
        self.keep_awake_mem = False
        self._lock = asyncio.Lock()
        self._speech_lock = asyncio.Lock()
        self.sched = Scheduler(cfg.backend_slots, cfg.low_slots, cfg.park_timeout)
        self._models_cache: dict[str, Any] | None = None
        self._client = httpx.AsyncClient(
            timeout=httpx.Timeout(connect=5.0, read=None, write=60.0, pool=5.0),
            limits=httpx.Limits(max_keepalive_connections=0, max_connections=64),
            headers={"connection": "close"},
            trust_env=False,
        )
        self._load_models_cache()

    # -- small helpers ------------------------------------------------------ #
    def _load_models_cache(self) -> None:
        try:
            self._models_cache = json.loads(Path(self.cfg.models_cache).read_text())
        except Exception:
            self._models_cache = None

    def _store_models_cache(self, payload: dict[str, Any]) -> None:
        self._models_cache = payload
        try:
            p = Path(self.cfg.models_cache)
            p.parent.mkdir(parents=True, exist_ok=True)
            tmp = p.with_suffix(".tmp")
            tmp.write_text(json.dumps(payload))
            tmp.replace(p)
        except Exception as exc:
            LOG.warning("models cache write failed: %s", exc)

    def model_known(self, model: str) -> bool:
        """Return False when the cached catalog proves this model ID does not exist."""
        cache = self._models_cache
        if not cache:
            return True
        return any(
            isinstance(m, dict) and m.get("id") == model
            for m in cache.get("data", [])
        )

    def note_request(self, priority: str) -> None:
        now = time.monotonic()
        self.last_real_request = now
        if priority == "low":
            self.last_low_request = now
        else:
            self.last_high_request = now

    async def healthy(self) -> bool:
        try:
            r = await self._client.get(
                self.cfg.backend_url + self.cfg.health_path,
                timeout=self.cfg.health_timeout,
            )
            return r.status_code == 200
        except Exception:
            return False

    async def note_backend_error(self, exc: Exception, where: str) -> None:
        """Probe health before marking the backend asleep on transport error."""
        alive = await self.healthy()
        LOG.warning(
            "backend error in %s (%s) -> %s",
            where, exc, "still up, staying ready" if alive else "unreachable, asleep",
        )
        if alive:
            self.state = "ready"
            self.last_real_request = time.monotonic()
        else:
            self.state = "asleep"
            self.speech_running = False

    def keep_awake(self) -> bool:
        if self.keep_awake_mem:
            return True
        try:
            return Path(self.cfg.keepawake_file).read_text().strip() in {"1", "on", "true"}
        except Exception:
            return False

    def effective_idle_timeout(self, local_hour: int | None = None) -> float:
        """Compute active idle timeout considering low-priority wake and night window."""
        timeout = self.cfg.idle_timeout
        if (
            self.cfg.low_idle_timeout > 0
            and self.last_low_request >= self.ready_since
            and self.last_high_request < self.ready_since
        ):
            timeout = self.cfg.low_idle_timeout
        if self.cfg.night_idle_timeout > 0 and self.cfg.night_hours is not None:
            start_h, end_h = self.cfg.night_hours
            hour = time.localtime().tm_hour if local_hour is None else local_hour
            in_night = (
                (start_h <= hour < end_h)
                if start_h <= end_h
                else (hour >= start_h or hour < end_h)
            )
            if in_night:
                timeout = min(timeout, self.cfg.night_idle_timeout)
        return timeout

    # -- off-peak / opportunistic / batch scheduling ----------------------- #
    def _off_peak_local(self, now_dt: datetime) -> tuple[bool, str]:
        """Off-peak from the config alone: schedule, or always open."""
        if self.cfg.low_allowed_hours:
            minute = now_dt.hour * 60 + now_dt.minute
            return is_in_time_windows(minute, self.cfg.low_allowed_hours), "schedule"
        return True, "unrestricted"

    def off_peak_now(self, now_dt: datetime | None = None) -> tuple[bool, str]:
        """Synchronous, I/O-free reading used by /metrics.

        It never talks to Home Assistant: it reports the last known answer and
        falls back to the local schedule. A metric scrape must not turn into an
        outbound request every 15 s.
        """
        if self.off_peak_override is not None:
            return self.off_peak_override, "override"
        if (self.cfg.low_ha_url and self.cfg.low_ha_entity
                and self._ha_off_peak_val is not None):
            return self._ha_off_peak_val, "ha"
        return self._off_peak_local(now_dt or datetime.now().astimezone())

    def _track_off_peak(self, active: bool, now_mono: float) -> None:
        """Record when the current off-peak period started; batch timing needs it."""
        if active:
            if self.off_peak_entered_at is None:
                self.off_peak_entered_at = now_mono
        else:
            self.off_peak_entered_at = None

    async def _ha_off_peak(self, now_mono: float) -> bool | None:
        """Read the HA boolean entity, cached; None when HA cannot be reached."""
        cached_at = self._ha_off_peak_at
        if cached_at is not None and self.cfg.low_ha_cache_s > 0:
            if now_mono - cached_at < self.cfg.low_ha_cache_s:
                return self._ha_off_peak_val
        url = f"{self.cfg.low_ha_url.rstrip('/')}/api/states/{self.cfg.low_ha_entity}"
        token = os.environ.get(self.cfg.low_ha_token_env, "")
        headers = {"authorization": f"Bearer {token}"} if token else {}
        try:
            r = await self._client.get(url, headers=headers, timeout=3.0)
            if r.status_code != 200:
                raise RuntimeError(f"HTTP {r.status_code}")
            body = r.json()
            if not isinstance(body, dict):
                raise RuntimeError("state payload is not an object")
            state = str(body.get("state", "")).strip().lower()
        except Exception as exc:
            LOG.warning("home-assistant off-peak read failed (%s): using the local "
                        "schedule", exc)
            return None
        allowed = {s.strip().lower() for s in self.cfg.low_ha_allowed_states}
        active = state in allowed
        self._ha_off_peak_val = active
        self._ha_off_peak_at = now_mono
        return active

    async def is_off_peak(self, now_dt: datetime | None = None,
                          now_mono: float | None = None) -> tuple[bool, str]:
        """Is low-priority work allowed by the clock? Precedence: admin > HA > hours."""
        now_dt = now_dt or datetime.now().astimezone()
        now_mono = time.monotonic() if now_mono is None else now_mono
        if self.off_peak_override is not None:
            self._track_off_peak(self.off_peak_override, now_mono)
            return self.off_peak_override, "override"
        if self.cfg.low_ha_url and self.cfg.low_ha_entity:
            active = await self._ha_off_peak(now_mono)
            if active is not None:
                self._track_off_peak(active, now_mono)
                return active, "ha"
            scheduled, _source = self._off_peak_local(now_dt)
            self._track_off_peak(scheduled, now_mono)
            return scheduled, "ha_fallback"
        active, source = self._off_peak_local(now_dt)
        self._track_off_peak(active, now_mono)
        return active, source

    async def check_low_admission(self, now_dt: datetime | None = None,
                                  now_mono: float | None = None) -> tuple[bool, int, str]:
        """Can a low-priority request start now? (allowed, retry_after_s, reason).

        A machine that is already awake is the cheapest moment to run background
        work, so low_allow_when_awake short-circuits the whole schedule. When it
        is off, only the off-peak window and its optional batch slots apply.
        """
        if now_mono is None:
            now_mono = time.monotonic()
        if self.state == "ready" and self.cfg.low_allow_when_awake:
            return True, 0, "opportunistic"

        now_dt = now_dt or datetime.now().astimezone()
        off_peak, _source = await self.is_off_peak(now_dt, now_mono)
        if not off_peak:
            if self.cfg.low_allowed_hours:
                retry = seconds_until_next_window(now_dt, self.cfg.low_allowed_hours)
            else:
                retry = 60
            return False, max(1, retry), "outside_off_peak"

        delay = self.cfg.low_batch_delay_s
        window = self.cfg.low_batch_window_s
        interval = self.cfg.low_batch_interval_s
        if delay > 0 or window > 0:
            if now_mono < self.low_batch_forced_until:
                return True, 0, "batch_forced"
            entered = self.off_peak_entered_at
            elapsed = max(0.0, now_mono - (now_mono if entered is None else entered))
            if interval > 0:
                pos = elapsed % interval
                if delay <= pos < delay + window:
                    return True, 0, "batch_open"
                if pos < delay:
                    wait = delay - pos
                else:
                    wait = interval - pos + delay
            else:
                # Une seule fenetre de batch par periode hors-pointe.
                if delay <= elapsed < delay + window:
                    return True, 0, "batch_open"
                wait = (delay - elapsed) if elapsed < delay else 60.0
            return False, max(1, int(math.ceil(wait))), "batch_waiting"

        return True, 0, "off_peak"

    async def _run(self, argv: list[str], timeout: float) -> int:
        if not argv:
            raise PowerError("no command configured")
        LOG.info("run: %s", " ".join(argv))
        proc = await asyncio.create_subprocess_exec(
            *argv,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
            env={**os.environ, "PATH": os.environ.get("PATH", "/usr/local/bin:/usr/bin:/bin")},
        )
        try:
            out, err = await asyncio.wait_for(proc.communicate(), timeout)
        except asyncio.TimeoutError:
            proc.kill()
            raise PowerError(f"command timed out after {timeout}s: {argv[0]}")
        if proc.returncode != 0:
            detail = " ".join(
                part.decode(errors="replace").strip()
                for part in (err, out)
                if part and part.strip()
            )[:300]
            raise PowerError(
                f"command failed ({proc.returncode}): {argv[0]}: {detail}"
            )
        if out:
            LOG.debug("out: %s", out.decode(errors="replace").strip()[:300])
        return proc.returncode

    async def _run_ok(self, argv: list[str], timeout: float) -> bool:
        try:
            await self._run(argv, timeout)
            return True
        except PowerError as exc:
            LOG.info("guard command says no: %s", exc)
            return False

    # -- on-demand speech server -------------------------------------------- #
    async def ensure_speech_started(self) -> bool:
        """Start the remote speech-to-speech service on demand when configured."""
        self.last_speech_activity = time.monotonic()
        if not self.cfg.speech_start_command:
            return True
        async with self._speech_lock:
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
        async with self._speech_lock:
            if self.active_speech_sessions > 0:
                return False
            try:
                await self._run(self.cfg.speech_stop_command, self.cfg.speech_command_timeout)
                self.speech_running = False
                LOG.info("stopped speech server (%s)", reason)
                return True
            except PowerError as exc:
                LOG.warning("speech stop command failed (%s): %s", reason, exc)
                return False

    async def _run_post_wake_check(self) -> None:
        if not self.cfg.post_wake_check_command:
            return
        try:
            await self._run(self.cfg.post_wake_check_command, self.cfg.post_wake_check_timeout)
            self.post_wake_warning = ""
        except PowerError as exc:
            self.post_wake_warning = str(exc)
            LOG.warning("post-wake check failed: %s", exc)

    # -- wake --------------------------------------------------------------- #
    async def _poll_until_healthy(self, deadline: float) -> bool:
        while time.monotonic() < deadline:
            if await self.healthy():
                return True
            await asyncio.sleep(self.cfg.poll_interval)
        return False

    async def ensure_ready(self) -> bool:
        """Wake the backend if needed. Single flight: concurrent callers share one wake."""
        if self.state == "ready":
            return True
        async with self._lock:
            if self.state == "ready":
                return True
            self.state = "waking"
            try:
                ok = await self._wake_sequence()
            except PowerError as exc:
                LOG.error("wake failed: %s", exc)
                ok = False
            if ok:
                self.state = "ready"
                self.ready_since = time.monotonic()
                self.wakes += 1
                self.last_wake_duration_s = round(max(0.0, self.ready_since - self.last_wake_at), 3)
                LOG.info("backend ready (cold start %.1fs)", self.last_wake_duration_s)
                if self.cfg.post_wake_check_command:
                    asyncio.create_task(self._run_post_wake_check())
            else:
                self.state = "asleep"
            return ok

    async def _wake_sequence(self) -> bool:
        self.last_wake_at = time.monotonic()
        if await self.healthy():
            self.consecutive_wake_failures = 0
            return True
        if self.consecutive_wake_failures >= 1:
            LOG.warning("previous wake failed (%d): cycling plug immediately",
                        self.consecutive_wake_failures)
            await self._power_off_plug()
            await asyncio.sleep(self.cfg.cycle_delay)
            if not await self._power_on():
                return False
            ok = await self._poll_until_healthy(time.monotonic() + self.cfg.wake_timeout)
            self.consecutive_wake_failures = 0 if ok else self.consecutive_wake_failures + 1
            return ok

        if not await self._power_on():
            return False
        if await self._poll_until_healthy(time.monotonic() + self.cfg.wake_timeout):
            self.consecutive_wake_failures = 0
            return True

        self.consecutive_wake_failures += 1
        if self.consecutive_wake_failures < self.cfg.cycle_after_failures:
            LOG.error(
                "no /health after %.0fs (failure %d/%d): leaving plug on, no cycle (%s)",
                self.cfg.wake_timeout, self.consecutive_wake_failures,
                self.cfg.cycle_after_failures, self.cfg.backend_url)
            return False

        LOG.warning("no /health after %.0fs over %d consecutive wakes: cycling plug",
                    self.cfg.wake_timeout, self.consecutive_wake_failures)
        await self._power_off_plug()
        await asyncio.sleep(self.cfg.cycle_delay)
        if not await self._power_on():
            return False
        ok = await self._poll_until_healthy(time.monotonic() + self.cfg.wake_timeout)
        if ok:
            self.consecutive_wake_failures = 0
        return ok

    async def _power_on(self) -> bool:
        if not self.cfg.wake_command:
            raise PowerError("wake.command is not configured")
        if self.last_plug_off_at:
            remaining = self.cfg.cycle_delay - (time.monotonic() - self.last_plug_off_at)
            if remaining > 0:
                LOG.info("plug cut %.1fs ago: waiting %.1fs before power-on",
                         time.monotonic() - self.last_plug_off_at, remaining)
                await asyncio.sleep(remaining)
        try:
            await self._run(self.cfg.wake_command, self.cfg.wake_command_timeout)
            return True
        except PowerError as exc:
            LOG.error("wake command failed: %s", exc)
            return False

    async def _power_off_plug(self) -> None:
        if self.cfg.plug_off_command:
            try:
                await self._run(self.cfg.plug_off_command, self.cfg.wake_command_timeout)
            except PowerError as exc:
                LOG.error("plug-off failed: %s", exc)
                raise
            self.last_plug_off_at = time.monotonic()

    # -- sleep -------------------------------------------------------------- #
    async def sleep_backend(self) -> bool:
        async with self._lock:
            if self.state != "ready":
                return False
            self.state = "sleeping"
            if self.cfg.pre_sleep_command and not await self._run_ok(
                    self.cfg.pre_sleep_command, self.cfg.pre_sleep_timeout):
                self.last_real_request = time.monotonic()
                self.ready_since = time.monotonic()
                self.state = "ready"
                LOG.info("node is in use, shutdown deferred")
                return False
            LOG.info("idle %.0fs -> shutting the node down",
                     time.monotonic() - max(self.last_real_request, self.ready_since))
            try:
                if self.cfg.poweroff_command:
                    await self._run(self.cfg.poweroff_command, 60)
                deadline = time.monotonic() + self.cfg.down_timeout
                while time.monotonic() < deadline:
                    if not await self.healthy():
                        break
                    await asyncio.sleep(2)
                else:
                    LOG.error("node still healthy after %.0fs; NOT cutting the plug",
                              self.cfg.down_timeout)
                    self.state = "ready"
                    return False
                down_at = time.monotonic()
                grace_end = down_at + self.cfg.plug_off_grace
                while time.monotonic() < grace_end:
                    await asyncio.sleep(min(2.0, max(0.0, grace_end - time.monotonic())))
                    if await self.healthy():
                        LOG.warning(
                            "node answered again %.0fs into the shutdown grace; NOT cutting "
                            "the plug (reboot or failed shutdown)",
                            time.monotonic() - down_at,
                        )
                        self.state = "ready"
                        self.ready_since = time.monotonic()
                        return False
                await self._power_off_plug()
                self.sleeps += 1
                self.speech_running = False
                LOG.info("node unreachable for %.0fs, plug off",
                         time.monotonic() - down_at)
                self.state = "asleep"
                return True
            except PowerError as exc:
                LOG.error("sleep failed: %s", exc)
                self.state = "ready" if await self.healthy() else "asleep"
                return False

    # -- background --------------------------------------------------------- #
    async def monitor_loop(self) -> None:
        """Notice the node going away, reap idle speech, and enforce idle shutdown."""
        while True:
            await asyncio.sleep(min(self.cfg.monitor_interval, 5)
                                 if self.state == "waking" else self.cfg.monitor_interval)
            try:
                if self.state == "ready":
                    if not await self.healthy():
                        await asyncio.sleep(2)
                        if not await self.healthy():
                            LOG.warning("backend unreachable -> asleep")
                            self.state = "asleep"
                            self.speech_running = False
                        continue
                    self.consecutive_wake_failures = 0
                    if (
                        self.cfg.speech_stop_command
                        and self.speech_running
                        and self.active_speech_sessions == 0
                        and self.cfg.speech_idle_timeout > 0
                        and (time.monotonic() - self.last_speech_activity) >= self.cfg.speech_idle_timeout
                    ):
                        await self.stop_speech_if_running("idle")
                    if self._idle_expired():
                        await self.sleep_backend()
                elif self.state in {"asleep", "sleeping"}:
                    self.state = "asleep"
                    self.asleep_ticks += 1
                    if self.asleep_ticks % 4 == 0 and await self.healthy():
                        LOG.warning("state said asleep but the backend answers -> ready")
                        self.state = "ready"
                        self.asleep_ticks = 0
                        self.ready_since = time.monotonic()
                        self.last_real_request = self.ready_since
            except asyncio.CancelledError:
                raise
            except Exception:
                LOG.exception("monitor error")

    def _idle_expired(self) -> bool:
        if not self.cfg.shutdown_enabled or self.keep_awake():
            return False
        if self.active_requests > 0 or self.active_speech_sessions > 0:
            return False
        now = time.monotonic()
        if now - self.ready_since < self.cfg.min_uptime:
            return False
        last = max(self.last_real_request, self.ready_since)
        return (now - last) >= self.effective_idle_timeout()


def auth_required(cfg: Config) -> bool:
    """True when at least one usable credential exists."""
    return bool(cfg.api_key) or any(client.key for client in cfg.clients)


def known_clients(cfg: Config) -> list[dict[str, str]]:
    """Clients advertised by /admin/status: name + priority, never a key."""
    usable = [{"name": c.name, "priority": c.priority} for c in cfg.clients if c.key]
    if usable:
        return usable
    implicit = LEGACY_CLIENT if cfg.api_key else ANONYMOUS_CLIENT
    return [{"name": implicit.name, "priority": implicit.priority}]


def resolve_client(cfg: Config, authorization: str) -> Client | None:
    """Map an Authorization header to a client record, or None when unauthorized."""
    token = authorization[7:] if authorization.startswith("Bearer ") else ""
    if not auth_required(cfg):
        return ANONYMOUS_CLIENT
    for client in cfg.clients:
        if client.key and token == client.key:
            return Client(name=client.name, priority=client.priority)
    if cfg.api_key and token == cfg.api_key:
        return LEGACY_CLIENT
    return None


def low_wake_refusal() -> dict[str, Any]:
    """Body for a low-priority request that finds the node asleep and may not wake it."""
    return {"error": {"message": "low-priority client cannot wake the backend "
                                 "(queue.low_can_wake = false)",
                      "type": "backend_asleep",
                      "priority": "low"}}


def sse_error(payload: dict[str, Any]) -> bytes:
    """OpenAI-style error as an SSE event: a cut stream must never look complete."""
    return f"event: error\ndata: {json.dumps(payload)}\n\n".encode()


def _render_metrics(gw: Gateway) -> str:
    now = time.monotonic()
    off_peak_active, _off_peak_source = gw.off_peak_now()
    idle_for = (
        max(0.0, now - max(gw.last_real_request, gw.ready_since))
        if gw.state == "ready"
        else 0.0
    )
    lines = [
        "# HELP bc250_gateway_state Current backend state (1 for active state).",
        "# TYPE bc250_gateway_state gauge",
    ]
    for st in ("asleep", "waking", "ready", "sleeping"):
        lines.append(f'bc250_gateway_state{{state="{st}"}} {1 if gw.state == st else 0}')
    lines.extend([
        "# HELP bc250_gateway_wakes_total Total cold/warm wakes completed.",
        "# TYPE bc250_gateway_wakes_total counter",
        f"bc250_gateway_wakes_total {gw.wakes}",
        "# HELP bc250_gateway_sleeps_total Total graceful shutdowns completed.",
        "# TYPE bc250_gateway_sleeps_total counter",
        f"bc250_gateway_sleeps_total {gw.sleeps}",
        "# HELP bc250_gateway_wake_failures_total Consecutive wake failures.",
        "# TYPE bc250_gateway_wake_failures_total gauge",
        f"bc250_gateway_wake_failures_total {gw.consecutive_wake_failures}",
        "# HELP bc250_gateway_unknown_model_rejects_total Requests rejected for unknown model without waking.",
        "# TYPE bc250_gateway_unknown_model_rejects_total counter",
        f"bc250_gateway_unknown_model_rejects_total {gw.unknown_model_rejects}",
        "# HELP bc250_gateway_no_wake_rejects_total Requests rejected due to X-BC250-No-Wake.",
        "# TYPE bc250_gateway_no_wake_rejects_total counter",
        f"bc250_gateway_no_wake_rejects_total {gw.no_wake_rejects}",
        "# HELP bc250_gateway_last_wake_duration_seconds Duration of the most recent wake in seconds.",
        "# TYPE bc250_gateway_last_wake_duration_seconds gauge",
        f"bc250_gateway_last_wake_duration_seconds {gw.last_wake_duration_s}",
        "# HELP bc250_gateway_active_requests Requests currently in flight or parked.",
        "# TYPE bc250_gateway_active_requests gauge",
        f"bc250_gateway_active_requests {gw.active_requests}",
        "# HELP bc250_gateway_active_speech_sessions Active Realtime WebSocket sessions.",
        "# TYPE bc250_gateway_active_speech_sessions gauge",
        f"bc250_gateway_active_speech_sessions {gw.active_speech_sessions}",
        "# HELP bc250_gateway_speech_running Whether on-demand speech service was started.",
        "# TYPE bc250_gateway_speech_running gauge",
        f"bc250_gateway_speech_running {1 if gw.speech_running else 0}",
        "# HELP bc250_gateway_keep_awake Whether keep-awake is active.",
        "# TYPE bc250_gateway_keep_awake gauge",
        f"bc250_gateway_keep_awake {1 if gw.keep_awake() else 0}",
        "# HELP bc250_gateway_idle_seconds Seconds since last real request while ready.",
        "# TYPE bc250_gateway_idle_seconds gauge",
        f"bc250_gateway_idle_seconds {idle_for:.1f}",
        "# HELP bc250_gateway_uma_warning Whether the latest post-wake check failed.",
        "# TYPE bc250_gateway_uma_warning gauge",
        f"bc250_gateway_uma_warning {1 if gw.post_wake_warning else 0}",
        "# HELP bc250_gateway_requests_total Proxied requests admitted by priority.",
        "# TYPE bc250_gateway_requests_total counter",
        f'bc250_gateway_requests_total{{priority="high"}} {gw.requests_by_priority["high"]}',
        f'bc250_gateway_requests_total{{priority="low"}} {gw.requests_by_priority["low"]}',
        "# HELP bc250_gateway_low_deferred_rejects_total Low-priority requests deferred "
        "by off-peak or batch scheduling.",
        "# TYPE bc250_gateway_low_deferred_rejects_total counter",
        f"bc250_gateway_low_deferred_rejects_total {gw.low_deferred_rejects}",
        "# HELP bc250_gateway_off_peak Whether low-priority work is allowed right now.",
        "# TYPE bc250_gateway_off_peak gauge",
        f"bc250_gateway_off_peak {1 if off_peak_active else 0}",
    ])
    if gw.sched.enabled:
        snap = gw.sched.snapshot()
        lines.extend([
            "# HELP bc250_gateway_queue_waiting Requests waiting in admission queue.",
            "# TYPE bc250_gateway_queue_waiting gauge",
            f'bc250_gateway_queue_waiting{{priority="high"}} {snap["waiting_high"]}',
            f'bc250_gateway_queue_waiting{{priority="low"}} {snap["waiting_low"]}',
            "# HELP bc250_gateway_queue_in_flight Requests holding an admission slot.",
            "# TYPE bc250_gateway_queue_in_flight gauge",
            f'bc250_gateway_queue_in_flight{{priority="high"}} {snap["running_high"]}',
            f'bc250_gateway_queue_in_flight{{priority="low"}} {snap["running_low"]}',
        ])
    return "\n".join(lines) + "\n"


# --------------------------------------------------------------------------- #
# app
# --------------------------------------------------------------------------- #
def build_app(gw: Gateway) -> FastAPI:
    cfg = gw.cfg
    app = FastAPI(title="bc250-gateway", docs_url=None, redoc_url=None, openapi_url=None)

    def caller(request: Request) -> Client | None:
        return resolve_client(cfg, request.headers.get("authorization", ""))

    def authorized_headers(headers: Any) -> bool:
        return resolve_client(cfg, headers.get("authorization", "")) is not None

    def forbidden() -> JSONResponse:
        return JSONResponse({"error": "forbidden", "detail": "high-priority key required"},
                            status_code=403)

    def wake_failure_payload() -> dict[str, Any]:
        return {"error": {"message": "BC-250 failed to wake",
                          "type": "backend_unavailable",
                          "wake_failures": gw.consecutive_wake_failures,
                          "hint": "plug is on but the backend never answered \u2014 if this is the "
                                  "first failure the plug is left alone; check the backend "
                                  "address before retrying"}}

    async def status_payload() -> dict[str, Any]:
        now = time.monotonic()
        off_peak, off_peak_source = await gw.is_off_peak(now_mono=now)
        low_ok, low_retry_s, low_reason = await gw.check_low_admission(now_mono=now)
        return {
            "state": gw.state,
            "wakes": gw.wakes,
            "sleeps": gw.sleeps,
            "wake_failures": gw.consecutive_wake_failures,
            "keep_awake": gw.keep_awake(),
            "active_requests": gw.active_requests,
            "active_speech_sessions": gw.active_speech_sessions,
            "speech_running": gw.speech_running,
            "idle_for_s": round(now - max(gw.last_real_request, gw.ready_since), 1)
            if gw.state == "ready"
            else None,
            "idle_timeout_s": cfg.idle_timeout,
            "effective_idle_timeout_s": gw.effective_idle_timeout()
            if gw.state == "ready"
            else cfg.idle_timeout,
            "post_wake_warning": gw.post_wake_warning or None,
            "backend": cfg.backend_url,
            "speech_backend": cfg.speech_url or None,
            "queue": gw.sched.snapshot(),
            "off_peak": off_peak,
            "off_peak_source": off_peak_source,
            "off_peak_override": gw.off_peak_override,
            "low_batch_open": (
                now < gw.low_batch_forced_until
                or (low_ok and low_reason in {"batch_open", "batch_forced"})
            ),
            "low_retry_after_s": low_retry_s,
            "low_deferred_rejects": gw.low_deferred_rejects,
            "clients": known_clients(cfg),
        }

    @app.get("/health")
    async def health() -> JSONResponse:
        return JSONResponse({"status": "ok", "backend": gw.state})

    @app.get("/metrics")
    async def metrics() -> Response:
        return Response(
            content=_render_metrics(gw),
            media_type="text/plain; version=0.0.4; charset=utf-8",
        )

    @app.get("/admin/status")
    async def admin_status(request: Request) -> JSONResponse:
        if caller(request) is None:
            return JSONResponse({"error": "unauthorized"}, status_code=401)
        return JSONResponse(await status_payload())

    @app.post("/admin/wake")
    async def admin_wake(request: Request) -> JSONResponse:
        client = caller(request)
        if client is None:
            return JSONResponse({"error": "unauthorized"}, status_code=401)
        if client.priority != "high":
            return forbidden()
        model = request.query_params.get("model", "").strip()
        wait_prewarm = request.query_params.get("wait", "").strip().lower() in {"1", "true", "yes"}
        raw_body = await request.body()
        if raw_body:
            try:
                body_json = json.loads(raw_body)
                if isinstance(body_json, dict):
                    if not model and isinstance(body_json.get("model"), str):
                        model = body_json["model"].strip()
                    if "wait" in body_json:
                        wait_prewarm = bool(body_json["wait"])
            except Exception:
                pass

        ok = await gw.ensure_ready()
        resp = {**await status_payload(), "ok": ok}
        if model:
            if not ok:
                resp["prewarm"] = "skipped"
            elif not gw.model_known(model):
                resp["prewarm"] = "unknown_model"
            elif wait_prewarm:
                warmed = await _prewarm_model(gw, model)
                resp["prewarm"] = "done" if warmed else "failed"
            else:
                asyncio.create_task(_prewarm_model(gw, model))
                resp["prewarm"] = "started"
        return JSONResponse(resp, status_code=200 if ok else 503)

    @app.post("/admin/keep-awake")
    async def admin_keep_awake(request: Request) -> JSONResponse:
        client = caller(request)
        if client is None:
            return JSONResponse({"error": "unauthorized"}, status_code=401)
        if client.priority != "high":
            return forbidden()
        body = await request.json()
        enabled = bool(body.get("enabled", True))
        gw.keep_awake_mem = enabled
        try:
            Path(cfg.keepawake_file).parent.mkdir(parents=True, exist_ok=True)
            Path(cfg.keepawake_file).write_text("1\n" if enabled else "0\n")
            persisted = True
        except Exception as exc:
            LOG.warning("keep-awake flag not persisted: %s", exc)
            persisted = False
        return JSONResponse({"keep_awake": enabled, "persisted": persisted})

    @app.post("/admin/off-peak")
    async def admin_off_peak(request: Request) -> JSONResponse:
        client = caller(request)
        if client is None:
            return JSONResponse({"error": "unauthorized"}, status_code=401)
        if client.priority != "high":
            return forbidden()
        body: Any = {}
        raw = await request.body()
        if raw:
            try:
                body = json.loads(raw)
            except Exception:
                return JSONResponse({"error": "invalid json"}, status_code=400)
        if not isinstance(body, dict):
            return JSONResponse({"error": "body must be an object"}, status_code=400)
        active: Any = body.get("active")
        if isinstance(active, str):
            text = active.strip().lower()
            if text in {"true", "1", "on", "yes"}:
                active = True
            elif text in {"false", "0", "off", "no"}:
                active = False
            elif text in {"auto", "null", "none", ""}:
                active = None
            else:
                return JSONResponse({"error": "active must be true, false or null"},
                                    status_code=400)
        elif active is not None and not isinstance(active, bool):
            active = bool(active)
        gw.off_peak_override = active
        if active:
            if gw.off_peak_entered_at is None:
                gw.off_peak_entered_at = time.monotonic()
        else:
            gw.off_peak_entered_at = None
        LOG.info("off-peak override -> %s (admin)", active)
        return JSONResponse({"off_peak_override": gw.off_peak_override})

    @app.post("/admin/low-batch/open")
    async def admin_low_batch_open(request: Request) -> JSONResponse:
        client = caller(request)
        if client is None:
            return JSONResponse({"error": "unauthorized"}, status_code=401)
        if client.priority != "high":
            return forbidden()
        body: Any = {}
        raw = await request.body()
        if raw:
            try:
                body = json.loads(raw)
            except Exception:
                return JSONResponse({"error": "invalid json"}, status_code=400)
        if not isinstance(body, dict):
            return JSONResponse({"error": "body must be an object"}, status_code=400)
        try:
            duration = max(0.0, float(body.get("duration_s", 1800.0)))
        except (TypeError, ValueError):
            return JSONResponse({"error": "duration_s must be a number"}, status_code=400)
        gw.low_batch_forced_until = time.monotonic() + duration
        remaining = max(0.0, gw.low_batch_forced_until - time.monotonic())
        LOG.info("low batch forced open for %.0fs (admin)", duration)
        return JSONResponse({"low_batch_forced_until_s": round(remaining, 1)})

    @app.post("/admin/sleep")
    async def admin_sleep(request: Request) -> JSONResponse:
        client = caller(request)
        if client is None:
            return JSONResponse({"error": "unauthorized"}, status_code=401)
        if client.priority != "high":
            return forbidden()
        ok = await gw.sleep_backend()
        return JSONResponse({**await status_payload(), "ok": ok},
                            status_code=200 if ok else 409)

    # -- OpenAI surface ----------------------------------------------------- #
    @app.get("/v1/models")
    async def models(request: Request) -> Response:
        client = caller(request)
        if client is None:
            return JSONResponse({"error": "unauthorized"}, status_code=401)
        if gw.state == "ready":
            try:
                r = await gw._client.get(cfg.backend_url + "/v1/models", timeout=10.0)
                if r.status_code == 200:
                    try:
                        gw._store_models_cache(r.json())
                    except Exception:
                        pass
                    return Response(r.content, status_code=200,
                                    media_type=r.headers.get("content-type", "application/json"))
            except Exception:
                pass
        if gw._models_cache is not None:
            return JSONResponse(gw._models_cache, headers={"x-bc250-state": gw.state})
        if client.priority == "low" and not cfg.low_can_wake:
            return JSONResponse(low_wake_refusal(), status_code=503)
        if request.headers.get("x-bc250-no-wake", "").strip().lower() in {"1", "true", "yes"}:
            gw.no_wake_rejects += 1
            return JSONResponse(
                {"error": {"message": "backend asleep (no-wake requested)", "type": "backend_asleep"}},
                status_code=503,
                headers={"x-bc250-state": gw.state},
            )
        if await gw.ensure_ready():
            try:
                r = await gw._client.get(cfg.backend_url + "/v1/models", timeout=10.0)
                gw._store_models_cache(r.json())
                return Response(r.content, status_code=200,
                                media_type=r.headers.get("content-type", "application/json"))
            except Exception as exc:
                return JSONResponse({"error": f"backend error: {exc}"}, status_code=502)
        return JSONResponse({"error": "backend unavailable"}, status_code=503)

    # -- Realtime (WebSocket) surface --------------------------------------- #
    @app.websocket("/v1/realtime")
    async def realtime(websocket: WebSocket) -> None:
        """Bridge OpenAI Realtime WebSocket to the speech-to-speech server."""
        if not authorized_headers(websocket.headers):
            await websocket.close(code=1008, reason="unauthorized")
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
                try:
                    await websocket.close(code=1011, reason="speech backend error")
                except Exception:
                    pass
        finally:
            now = time.monotonic()
            gw.last_real_request = now
            gw.last_high_request = now
            gw.last_speech_activity = now
            gw.active_speech_sessions = max(0, gw.active_speech_sessions - 1)
            gw.active_requests = max(0, gw.active_requests - 1)

    if cfg.batch_enabled:
        batch_dir = Path(cfg.batch_state_dir) if cfg.batch_state_dir \
            else Path(cfg.models_cache).parent / "batch"
        manager = BatchManager(batch_dir, gw, cfg, caller, apply_reasoning_defaults)
        install_batch_api(app, manager)
        app.state.batch_manager = manager
        LOG.info("batch API enabled, state in %s", batch_dir)

    @app.api_route("/{path:path}", methods=["GET", "POST", "PUT", "PATCH", "DELETE", "OPTIONS"])
    async def proxy(path: str, request: Request) -> Response:
        client = caller(request)
        if client is None:
            return JSONResponse({"error": "unauthorized"}, status_code=401)

        body = await request.body()
        payload: Any = None
        want_stream = False
        req_model: str | None = None
        if body:
            try:
                payload = json.loads(body)
                want_stream = bool(payload.get("stream"))
                if isinstance(payload, dict) and isinstance(payload.get("model"), str):
                    req_model = payload["model"]
            except Exception:
                want_stream = False

        if (
            path.startswith("v1/")
            and req_model
            and not gw.model_known(req_model)
        ):
            gw.unknown_model_rejects += 1
            LOG.warning(
                "unknown model %r from %s ua=%r xff=%r -> 404 without wake "
                "(idle clock untouched)",
                req_model,
                request.client.host if request.client else "?",
                request.headers.get("user-agent"),
                request.headers.get("x-forwarded-for"),
            )
            return JSONResponse(
                {"error": {"message": f"no router for requested model: {req_model}",
                           "type": "invalid_request_error", "param": "model",
                           "code": "model_not_found"}},
                status_code=404,
                headers={"x-bc250-state": gw.state},
            )

        no_wake = request.headers.get("x-bc250-no-wake", "").strip().lower() in {"1", "true", "yes"}
        if path.startswith("v1/") and no_wake and gw.state != "ready":
            gw.no_wake_rejects += 1
            return JSONResponse(
                {"error": {"message": "backend asleep (no-wake requested)",
                           "type": "backend_asleep"}},
                status_code=503,
                headers={"x-bc250-state": gw.state},
            )

        priority = client.priority
        if priority == "high" and path.startswith("v1/"):
            hdr_prio = request.headers.get("x-bc250-priority", "").strip().lower()
            if hdr_prio == "low":
                priority = "low"
            elif req_model and req_model in cfg.low_models and hdr_prio != "high":
                priority = "low"

        if priority == "low" and path.startswith("v1/"):
            allowed, retry_s, reason = await gw.check_low_admission()
            if not allowed:
                gw.low_deferred_rejects += 1
                LOG.info("low-priority request deferred (%s), retry in %ss", reason, retry_s)
                return JSONResponse(
                    {"error": {"message": f"low-priority deferred ({reason})",
                               "type": "off_peak_deferred",
                               "retry_after_s": retry_s}},
                    status_code=503,
                    headers={"retry-after": str(retry_s), "x-bc250-state": gw.state},
                )

        if apply_reasoning_defaults(gw.cfg, path, payload):
            body = json.dumps(payload, ensure_ascii=False, separators=(",", ":")).encode()

        gw.requests_by_priority[priority] += 1
        gw.note_request(priority)
        gw.active_requests += 1
        handed_to_stream = False
        was_ready_at_entry = (gw.state == "ready")
        try:
            fwd_headers = {k: v for k, v in request.headers.items() if k.lower() not in HOP_HEADERS}
            url = f"{cfg.backend_url}/{path}"
            if request.url.query:
                url += "?" + request.url.query

            if want_stream:
                handed_to_stream = True
                stream_headers = {"cache-control": "no-cache"}
                if gw.state != "ready":
                    stream_headers["x-bc250-state"] = gw.state
                else:
                    stream_headers["x-bc250-state"] = "ready"
                    stream_headers["x-bc250-wake-ms"] = "0"
                return StreamingResponse(
                    _tracked(gw, _admit_then_stream(gw, priority, request.method, url,
                                                    fwd_headers, body, req_model),
                             priority=priority),
                    media_type="text/event-stream",
                    headers=stream_headers,
                )

            wake_ms = 0
            if priority == "low" and gw.state != "ready":
                if not cfg.low_can_wake:
                    return JSONResponse(low_wake_refusal(), status_code=503)
                t_wake = time.monotonic()
                if not await gw.ensure_ready():
                    return JSONResponse(wake_failure_payload(), status_code=503)
                wake_ms = int(round((time.monotonic() - t_wake) * 1000))

            ticket: Ticket | None = None
            try:
                if gw.sched.enabled:
                    ticket = await gw.sched.acquire(priority)
            except QueueTimeout as exc:
                return JSONResponse(
                    {"error": {"message": str(exc), "type": "queue_timeout",
                               "priority": priority}},
                    status_code=429,
                    headers={"Retry-After": "5"},
                )

            try:
                if gw.state == "ready":
                    ok = True
                elif priority == "low" and not cfg.low_can_wake:
                    return JSONResponse(low_wake_refusal(), status_code=503)
                else:
                    t_wake = time.monotonic()
                    ok = await gw.ensure_ready()
                    wake_ms = int(round((time.monotonic() - t_wake) * 1000))

                if not ok:
                    return JSONResponse(wake_failure_payload(), status_code=503)

                if req_model and req_model in cfg.speech_stop_for_models:
                    await gw.stop_speech_if_running(f"model {req_model}")

                try:
                    r = await gw._client.request(request.method, url, headers=fwd_headers, content=body,
                                                 timeout=httpx.Timeout(600.0, connect=10.0))
                except httpx.RequestError as exc:
                    await gw.note_backend_error(exc, "proxy")
                    return JSONResponse({"error": {"message": f"backend error: {exc}"}}, status_code=502)
                out_headers = {k: v for k, v in r.headers.items() if k.lower() not in HOP_HEADERS}
                if path.startswith("v1/"):
                    out_headers["x-bc250-state"] = "ready" if was_ready_at_entry else "woken"
                    out_headers["x-bc250-wake-ms"] = str(wake_ms)
                return Response(r.content, status_code=r.status_code, headers=out_headers)
            finally:
                if ticket is not None:
                    ticket.release()
        finally:
            gw.note_request(priority)
            if not handed_to_stream:
                gw.active_requests = max(0, gw.active_requests - 1)

    return app


async def _prewarm_model(gw: Gateway, model: str) -> bool:
    try:
        r = await gw._client.post(
            f"{gw.cfg.backend_url}/v1/chat/completions",
            json={
                "model": model,
                "messages": [{"role": "user", "content": "hi"}],
                "max_tokens": 1,
                "stream": False,
            },
            timeout=httpx.Timeout(180.0, connect=10.0),
        )
        ok = r.status_code == 200
        LOG.info("prewarm %s -> status %s", model, r.status_code)
        return ok
    except Exception as exc:
        LOG.warning("prewarm %s failed: %s", model, exc)
        return False


async def _wait_for_speech(gw: Gateway, url: str, timeout: float) -> bool:
    """Poll the speech server TCP port until it accepts connections or times out."""
    from urllib.parse import urlsplit
    parts = urlsplit(url)
    host = parts.hostname or ""
    port = parts.port or (443 if parts.scheme == "wss" else 80)
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        try:
            _, writer = await asyncio.wait_for(
                asyncio.open_connection(host, port), timeout=2.0)
            writer.close()
            return True
        except Exception:
            pass
        await asyncio.sleep(2.0)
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


def _tracked(gw: Gateway, agen, priority: str = "high"):
    """Keep idle clock refreshed per streamed chunk and release active_requests on exit."""
    async def run():
        try:
            async for chunk in agen:
                gw.note_request(priority)
                yield chunk
        finally:
            gw.active_requests = max(0, gw.active_requests - 1)
            gw.note_request(priority)
    return run()


async def _stream_upstream(gw: Gateway, method: str, url: str, headers: dict[str, str],
                           body: bytes):
    try:
        async with gw._client.stream(method, url, headers=headers, content=body,
                                     timeout=httpx.Timeout(connect=10.0, read=None,
                                                           write=60.0, pool=5.0)) as r:
            if r.status_code >= 400:
                detail = (await r.aread()).decode(errors="replace")
                yield f"event: error\ndata: {json.dumps({'status': r.status_code, 'detail': detail[:2000]})}\n\n".encode()
                return
            async for chunk in r.aiter_raw():
                yield chunk
    except httpx.RequestError as exc:
        await gw.note_backend_error(exc, "stream")
        yield f"event: error\ndata: {json.dumps({'detail': f'backend error: {exc}'})}\n\n".encode()


async def _stream_when_ready(gw: Gateway, priority: str, method: str, url: str,
                             headers: dict[str, str], body: bytes,
                             model: str | None = None):
    """Relay the stream once a slot is held, waking the node single-flight if needed."""
    if gw.state != "ready":
        if priority == "low" and not gw.cfg.low_can_wake:
            yield sse_error(low_wake_refusal())
            return
        async for chunk in _wake_then_stream(gw, method, url, headers, body, model=model):
            yield chunk
        return
    if model and model in gw.cfg.speech_stop_for_models:
        await gw.stop_speech_if_running(f"model {model}")
    async for chunk in _stream_upstream(gw, method, url, headers, body):
        yield chunk


async def _wake_comments(gw: Gateway, started: float, result: dict[str, bool]):
    """Emit ': bc250-waking' comments while the machine boots; sets result['ok']."""
    yield b": bc250-waking\n\n"
    wake_task = asyncio.create_task(gw.ensure_ready())
    state_hint = 5
    while not wake_task.done():
        done, _ = await asyncio.wait({wake_task}, timeout=state_hint)
        if done:
            break
        yield f": bc250-waking {int(time.monotonic() - started)}s\n\n".encode()
        state_hint = min(state_hint + 5, 20)
    result["ok"] = wake_task.result()


async def _admit_then_stream(gw: Gateway, priority: str, method: str, url: str,
                             headers: dict[str, str], body: bytes,
                             model: str | None = None):
    """Wait for an admission ticket, keeping the SSE socket warm while parked."""
    if not gw.sched.enabled:
        async for chunk in _stream_when_ready(gw, priority, method, url, headers, body, model=model):
            yield chunk
        return

    wake_started = time.monotonic()
    if priority == "low" and gw.state != "ready":
        if not gw.cfg.low_can_wake:
            yield sse_error(low_wake_refusal())
            return
        result: dict[str, bool] = {"ok": False}
        async for chunk in _wake_comments(gw, wake_started, result):
            yield chunk
        if not result["ok"]:
            yield sse_error({"detail": "BC-250 failed to wake"})
            return
        yield f": bc250-ready {int(time.monotonic() - wake_started)}s\n\n".encode()

    started = time.monotonic()
    acquire = asyncio.create_task(gw.sched.acquire(priority))
    ticket: Ticket | None = None
    try:
        await asyncio.sleep(0)
        if not acquire.done():
            yield b": bc250-parked\n\n"
        hint = 5
        while not acquire.done():
            done, _ = await asyncio.wait({acquire}, timeout=hint)
            if done:
                break
            yield f": bc250-parked {int(time.monotonic() - started)}s\n\n".encode()
            hint = min(hint + 5, 20)
        ticket = acquire.result()
    except QueueTimeout as exc:
        yield sse_error({"error": {"message": str(exc), "type": "queue_timeout",
                                   "priority": priority}})
        return
    finally:
        if acquire.cancelled():
            pass
        elif not acquire.done():
            acquire.cancel()
        elif ticket is None and acquire.exception() is None:
            acquire.result().release()

    try:
        async for chunk in _stream_when_ready(gw, priority, method, url, headers, body, model=model):
            yield chunk
    finally:
        ticket.release()


async def _wake_then_stream(gw: Gateway, method: str, url: str, headers: dict[str, str],
                            body: bytes, model: str | None = None):
    """Emit SSE comments while the machine boots, then the real stream."""
    started = time.monotonic()
    result: dict[str, bool] = {"ok": False}
    async for chunk in _wake_comments(gw, started, result):
        yield chunk
    if not result["ok"]:
        yield sse_error({"detail": "BC-250 failed to wake"})
        return
    yield f": bc250-ready {int(time.monotonic() - started)}s\n\n".encode()
    if model and model in gw.cfg.speech_stop_for_models:
        await gw.stop_speech_if_running(f"model {model}")
    async for chunk in _stream_upstream(gw, method, url, headers, body):
        yield chunk


# --------------------------------------------------------------------------- #
# main
# --------------------------------------------------------------------------- #
def main() -> int:
    cfg_path = os.environ.get("BC250_GATEWAY_CONFIG", "/etc/bc250-gateway/config.toml")
    logging.basicConfig(
        level=os.environ.get("BC250_GATEWAY_LOG_LEVEL", "INFO"),
        format="%(asctime)s %(levelname)s %(message)s",
    )
    cfg = Config.load(cfg_path)
    gw = Gateway(cfg)
    app = build_app(gw)

    @app.on_event("startup")
    async def _startup() -> None:
        app.state.monitor = asyncio.create_task(gw.monitor_loop())
        manager = getattr(app.state, "batch_manager", None)
        if manager is not None:
            await manager.start()
        if await gw.healthy():
            gw.state = "ready"
            gw.ready_since = time.monotonic()
            gw.last_real_request = gw.ready_since
            LOG.info("backend already up at start")

    @app.on_event("shutdown")
    async def _shutdown() -> None:
        task = getattr(app.state, "monitor", None)
        if task:
            task.cancel()

    LOG.info("listening on %s:%s -> %s", cfg.listen, cfg.port, cfg.backend_url)
    uvicorn.run(app, host=cfg.listen, port=cfg.port, log_level="warning", access_log=False)
    return 0


if __name__ == "__main__":
    sys.exit(main())
