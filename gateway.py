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
import contextlib
import json
import logging
import math
import os
import sys
import time
from datetime import datetime
from pathlib import Path
from typing import Any

import httpx
import uvicorn
from websockets.asyncio.client import connect as ws_connect
from websockets.exceptions import ConnectionClosed
from fastapi import FastAPI, Request, WebSocket, WebSocketDisconnect
from fastapi.responses import JSONResponse, Response, StreamingResponse

from batch_api import BatchManager, install as install_batch_api
from config import (
    ANONYMOUS_CLIENT as ANONYMOUS_CLIENT,
    LEGACY_CLIENT as LEGACY_CLIENT,
    MIN_LOW_PARK_TIMEOUT_S as MIN_LOW_PARK_TIMEOUT_S,  # noqa: PLC0414 - re-export
    Client as Client,
    Config as Config,
    _parse_night_hours as _parse_night_hours,
    _parse_time_windows as _parse_time_windows,
    apply_reasoning_defaults as apply_reasoning_defaults,
    is_in_time_windows as is_in_time_windows,
    seconds_until_next_window as seconds_until_next_window,
)
from maintenance import (
    DEFAULT_TTL_S as DEFAULT_TTL_S,
    MAX_TTL_S as MAX_TTL_S,
    MaintenanceState as MaintenanceState,
    deferred_payload as deferred_payload,
)
from metrics import _render_metrics as _render_metrics
from scheduler import (
    QueueTimeout as QueueTimeout,
    Scheduler as Scheduler,
    Ticket as Ticket,
)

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
        self._ha_off_peak_failed_at: float | None = None
        self.post_wake_warning = ""
        self.asleep_ticks = 0
        self.keep_awake_mem = False
        # Maintenance folds into the existing admission path. The flag saved
        # here is the keep-awake value active before maintenance began.
        self.maintenance = MaintenanceState()
        self.maintenance_deferred_rejects = 0
        self._lock = asyncio.Lock()
        self._speech_lock = asyncio.Lock()
        self.sched = Scheduler(cfg.backend_slots, cfg.low_slots,
                               cfg.resolved_park_timeout())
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

    def set_keep_awake(self, enabled: bool) -> bool:
        """Single write path for the keep-awake flag (admin and maintenance)."""
        self.keep_awake_mem = enabled
        try:
            path = Path(self.cfg.keepawake_file)
            path.parent.mkdir(parents=True, exist_ok=True)
            tmp = path.with_suffix(".tmp")
            tmp.write_text("1\n" if enabled else "0\n")
            tmp.replace(path)
            return True
        except Exception as exc:
            LOG.warning("keep-awake flag not persisted: %s", exc)
            return False

    def maybe_expire_maintenance(self, now_mono: float | None = None) -> bool:
        """Expire from the monitor loop, or lazily when a reader notices."""
        if not self.maintenance.due(now_mono):
            return False
        saved = self.maintenance.saved_keep_awake
        self.maintenance.disable()
        if saved is not None:
            self.set_keep_awake(saved)
        LOG.info("maintenance expired (ttl); keep-awake restored to %s", saved)
        return True

    def enable_maintenance(self, reason: str, ttl_s: float) -> None:
        if not self.maintenance.enabled:
            self.maintenance.saved_keep_awake = self.keep_awake()
        self.maintenance.enable(reason, ttl_s)
        self.set_keep_awake(True)
        LOG.info("maintenance enabled: %r, ttl=%ss", reason, ttl_s)

    def disable_maintenance(self) -> None:
        if not self.maintenance.enabled:
            return
        saved = self.maintenance.saved_keep_awake
        self.maintenance.disable()
        if saved is not None:
            self.set_keep_awake(saved)
        LOG.info("maintenance released; keep-awake restored to %s", saved)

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

        It never talks to Home Assistant: it reuses the last successful HA answer
        only while that answer is younger than queue.low_ha_cache_s, then falls
        back to the local schedule. A metric scrape must not turn into an
        outbound request every 15 s, and a stale boolean must not outlive the
        cache either -- is_off_peak() already stops trusting it at that age.
        """
        if self.off_peak_override is not None:
            return self.off_peak_override, "override"
        cached_at = self._ha_off_peak_at
        if (
            self.cfg.low_ha_url
            and self.cfg.low_ha_entity
            and self._ha_off_peak_val is not None
            and cached_at is not None
            and self.cfg.low_ha_cache_s > 0
            and time.monotonic() - cached_at < self.cfg.low_ha_cache_s
        ):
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
        if (
            cached_at is not None
            and self.cfg.low_ha_cache_s > 0
            and now_mono - cached_at < self.cfg.low_ha_cache_s
        ):
            return self._ha_off_peak_val
        # A failed read is cached too: otherwise /admin/status (is_off_peak then
        # check_low_admission) and every low request pay two 3 s GETs each.
        failed_at = self._ha_off_peak_failed_at
        if (
            failed_at is not None
            and self.cfg.low_ha_cache_s > 0
            and now_mono - failed_at < self.cfg.low_ha_cache_s
        ):
            return None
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
            self._ha_off_peak_failed_at = now_mono
            return None
        allowed = self.cfg.low_ha_allowed_states
        active = state in allowed
        self._ha_off_peak_val = active
        self._ha_off_peak_at = now_mono
        self._ha_off_peak_failed_at = None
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
                                  now_mono: float | None = None,
                                  off_peak: tuple[bool, str] | None = None
                                  ) -> tuple[bool, int, str]:
        """Can a low-priority request start now? (allowed, retry_after_s, reason).

        A machine that is already awake is the cheapest moment to run background
        work, so low_allow_when_awake short-circuits the whole schedule. When it
        is off, only the off-peak window and its optional batch slots apply.

        Pass `off_peak` (the value of is_off_peak()) when the caller already has
        it: recomputing it re-reads Home Assistant, and a caller that needs both
        would otherwise pay the probe twice.
        """
        if now_mono is None:
            now_mono = time.monotonic()
        self.maybe_expire_maintenance(now_mono)
        if self.maintenance.enabled:
            return False, self.maintenance.remaining_s(now_mono), "maintenance"
        if self.state == "ready" and self.cfg.low_allow_when_awake:
            return True, 0, "opportunistic"

        now_dt = now_dt or datetime.now().astimezone()
        if off_peak is None:
            off_peak = await self.is_off_peak(now_dt, now_mono)
        off_peak_active, _source = off_peak
        if not off_peak_active:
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
                wait = delay - pos if pos < delay else interval - pos + delay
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
        except TimeoutError:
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
            self.maybe_expire_maintenance()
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
        gw.maybe_expire_maintenance(now)
        off_peak, off_peak_source = await gw.is_off_peak(now_mono=now)
        low_ok, low_retry_s, low_reason = await gw.check_low_admission(
            now_mono=now, off_peak=(off_peak, off_peak_source))
        return {
            "state": gw.state,
            "wakes": gw.wakes,
            "sleeps": gw.sleeps,
            "wake_failures": gw.consecutive_wake_failures,
            "keep_awake": gw.keep_awake(),
            "maintenance": gw.maintenance.status(),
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
        persisted = gw.set_keep_awake(enabled)
        return JSONResponse({"keep_awake": enabled, "persisted": persisted})

    @app.post("/admin/maintenance")
    async def admin_maintenance(request: Request) -> JSONResponse:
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
        enabled = body.get("enabled")
        if not isinstance(enabled, bool):
            return JSONResponse({"error": "enabled must be a boolean"}, status_code=400)
        if not enabled:
            gw.disable_maintenance()
            return JSONResponse({**gw.maintenance.status(), "ok": True})
        reason = body.get("reason", "")
        if not isinstance(reason, str):
            return JSONResponse({"error": "reason must be a string"}, status_code=400)
        ttl: Any = body.get("ttl_seconds", DEFAULT_TTL_S)
        if isinstance(ttl, bool) or not isinstance(ttl, (int, float)):
            return JSONResponse({"error": "ttl_seconds must be a number"}, status_code=400)
        ttl = float(ttl)
        if not math.isfinite(ttl) or ttl <= 0 or ttl > MAX_TTL_S:
            return JSONResponse(
                {"error": f"ttl_seconds must be greater than 0 and at most {MAX_TTL_S}"},
                status_code=400,
            )
        gw.enable_maintenance(reason.strip(), ttl)
        return JSONResponse({**gw.maintenance.status(), "ok": True})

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
                    with contextlib.suppress(Exception):
                        gw._store_models_cache(r.json())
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
                with contextlib.suppress(Exception):
                    await websocket.close(code=1011, reason="speech backend error")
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
            if hdr_prio == "low" or (req_model and req_model in cfg.low_models and hdr_prio != "high"):
                priority = "low"

        if priority == "low" and path.startswith("v1/"):
            allowed, retry_s, reason = await gw.check_low_admission()
            if not allowed:
                gw.low_deferred_rejects += 1
                LOG.info("low-priority request deferred (%s), retry in %ss", reason, retry_s)
                if reason == "maintenance":
                    gw.maintenance.deferred_rejects += 1
                    gw.maintenance_deferred_rejects += 1
                return JSONResponse(
                    deferred_payload(retry_s, reason),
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
            # Un client low que low_can_wake interdit est refusé tout de suite,
            # sans réveil et sans passer par la file : c'est le contrat historique.
            if priority == "low" and gw.state != "ready" and not cfg.low_can_wake:
                return JSONResponse(low_wake_refusal(), status_code=503)

            # Le réveil vient APRÈS l'admission, pour les deux priorités : une
            # requête qui finira en QueueTimeout ne doit pas payer un boot à
            # froid ni garder la carte éveillée. Quand la file est active,
            # park_timeout court donc depuis l'admission, pas depuis l'arrivée.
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

    # Un low que low_can_wake interdit est refusé avant la file, comme en
    # non-streaming : ni réveil, ni ticket consommé pour rien.
    if priority == "low" and gw.state != "ready" and not gw.cfg.low_can_wake:
        yield sse_error(low_wake_refusal())
        return

    # Le réveil est fait par _stream_when_ready(), une fois le ticket obtenu :
    # une requête qui expire dans la file ne boote donc jamais la machine, et
    # park_timeout court depuis l'admission quand la file est active.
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
