"""Backend lifecycle: smart-plug wake, graceful sleep, monitor loop."""
from __future__ import annotations

import asyncio
import logging
import os
import time
from pathlib import Path
from typing import TYPE_CHECKING, Any

import audit_log
from telemetry import observe_wake_duration

if TYPE_CHECKING:
    from gateway import Gateway

LOG = logging.getLogger("bc250-gateway")

# Wake polling starts tight -- a node that was just powered on answers within a
# second or two -- then backs off to cfg.poll_interval so a long cold start does
# not hammer /health for three minutes.
WAKE_POLL_START_S = 0.5
# Slice of every shutdown wait: short enough that an incoming high-priority
# request cancels the poweroff in well under a second, long enough to stay free.
SHUTDOWN_WAIT_SLICE_S = 0.5
# Upper bound on how long the keep-awake cache may trust an unchanged stat():
# an external writer whose rewrite lands in the same filesystem timestamp tick
# would otherwise be invisible for the rest of the process's life.
KEEP_AWAKE_CACHE_MAX_AGE_S = 60.0


class PowerError(RuntimeError):
    pass


def wake_failure_payload(gw: Gateway) -> dict[str, Any]:
    return {"error": {"message": "BC-250 failed to wake",
                      "type": "backend_unavailable",
                      "wake_failures": gw.consecutive_wake_failures,
                      "hint": "plug is on but the backend never answered \u2014 if this is the "
                              "first failure the plug is left alone; check the backend "
                              "address before retrying"}}


class PowerMixin:
    """Sleep/wake state machine, health probe and idle shutdown."""

    # Cache of (stat key, flag, read time) for the keep-awake file: keep_awake()
    # then costs one stat() instead of a read on every monitor tick.
    _keep_awake_file_cache: tuple[tuple[int, int] | None, bool, float] = (None, False, 0.0)
    # monotonic() at which the in-flight shutdown claimed the state machine.
    _sleep_started_at: float = 0.0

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
        # Serialized with the monitor loop and the sleep sequence: this used to
        # write `state` bare, and could clobber a wake that started meanwhile.
        async with self._lock:
            if alive:
                self.state = "ready"
                self.last_real_request = time.monotonic()
            else:
                self.state = "asleep"
                self.speech_running = False
                warmup = getattr(self, "warmup", None)
                if warmup is not None:
                    warmup.cancel("sleep")

    def keep_awake(self) -> bool:
        """Read the keep-awake flag without blocking the event loop.

        The file is re-read only when its stat changes, and set_keep_awake()
        refreshes the cache directly, so the monitor loop's idle verdict costs a
        stat() instead of a full read every tick. The entry also ages out, so an
        external rewrite that does not move the stat still lands within a minute.
        """
        if self.keep_awake_mem:
            return True
        try:
            st = os.stat(self.cfg.keepawake_file)
        except OSError:
            return False
        key = (st.st_mtime_ns, st.st_size)
        cached_key, cached_value, read_at = self._keep_awake_file_cache
        now = time.monotonic()
        if cached_key == key and (now - read_at) < KEEP_AWAKE_CACHE_MAX_AGE_S:
            return cached_value
        try:
            value = Path(self.cfg.keepawake_file).read_text().strip() in {"1", "on", "true"}
        except OSError:
            return False
        self._keep_awake_file_cache = (key, value, now)
        return value

    def set_keep_awake(self, enabled: bool) -> bool:
        """Single write path for the keep-awake flag (admin and maintenance)."""
        self.keep_awake_mem = enabled
        try:
            path = Path(self.cfg.keepawake_file)
            path.parent.mkdir(parents=True, exist_ok=True)
            tmp = path.with_suffix(".tmp")
            tmp.write_text("1\n" if enabled else "0\n")
            tmp.replace(path)
        except Exception as exc:
            LOG.warning("keep-awake flag not persisted: %s", exc)
            return False
        try:
            st = path.stat()
            self._keep_awake_file_cache = (
                (st.st_mtime_ns, st.st_size), enabled, time.monotonic())
        except OSError:
            self._keep_awake_file_cache = (None, False, 0.0)
        return True

    def _audit(self, event: str, **kwargs: Any) -> None:
        """Best-effort audit record (#456): never raises, never blocks a caller.

        AuditLog.record already swallows its own failures; the getattr guard
        keeps PowerMixin usable on bare test doubles built without __init__.
        """
        log = getattr(self, "audit_log", None)
        if log is None:
            return
        try:
            log.record(event, **kwargs)
        except Exception as exc:  # noqa: BLE001 - audit never fails the caller
            LOG.debug("audit record %s dropped: %s", event, exc)

    def _maintenance_span_s(self) -> float | None:
        m = self.maintenance
        if m.enabled_at is None or m.expires_at is None:
            return None
        return m.expires_at - m.enabled_at

    def maybe_expire_maintenance(self, now_mono: float | None = None) -> bool:
        """Expire from the monitor loop, or lazily when a reader notices."""
        if not self.maintenance.due(now_mono):
            return False
        saved = self.maintenance.saved_keep_awake
        reason = self.maintenance.reason
        ttl_s = self._maintenance_span_s()
        self.maintenance.disable()
        if saved is not None:
            self.set_keep_awake(saved)
        LOG.info("maintenance expired (ttl); keep-awake restored to %s", saved)
        self._audit("maintenance_expired", reason=reason, ttl_seconds=ttl_s,
                    result="expired")
        return True

    def enable_maintenance(self, reason: str, ttl_s: float, *,
                           actor: str = "system") -> None:
        if not self.maintenance.enabled:
            self.maintenance.saved_keep_awake = self.keep_awake()
        self.maintenance.enable(reason, ttl_s)
        self.set_keep_awake(True)
        # Maintenance stops ALL inference: an in-flight post-wake warmup must
        # not keep hammering the backend for its whole timeout.
        warmup = getattr(self, "warmup", None)
        if warmup is not None:
            warmup.cancel("maintenance")
        LOG.info("maintenance enabled: %r, ttl=%ss", reason, ttl_s)
        self._audit("maintenance_on", actor=actor, reason=reason,
                    ttl_seconds=ttl_s, result="ok")

    def disable_maintenance(self, *, actor: str = "system",
                            reason: str = "") -> None:
        if not self.maintenance.enabled:
            return
        saved = self.maintenance.saved_keep_awake
        previous_reason = self.maintenance.reason
        ttl_s = self._maintenance_span_s()
        self.maintenance.disable()
        if saved is not None:
            self.set_keep_awake(saved)
        LOG.info("maintenance released; keep-awake restored to %s", saved)
        self._audit("maintenance_off", actor=actor,
                    reason=reason or previous_reason, ttl_seconds=ttl_s,
                    result="ok")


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
        """Poll /health, tight right after power-on and backing off to poll_interval."""
        interval = min(WAKE_POLL_START_S, self.cfg.poll_interval)
        while time.monotonic() < deadline:
            if await self.healthy():
                return True
            await asyncio.sleep(min(interval, max(0.0, deadline - time.monotonic())))
            interval = min(interval * 2, self.cfg.poll_interval)
        return False

    async def ensure_ready(self, model: str | None = None, *, warmup: bool = True) -> bool:
        """Wake the backend if needed. Single flight: concurrent callers share one wake.

        ``model`` is the model the caller is about to use when it knows it. A
        wake claimed by a targeted caller never starts the post-wake warmup:
        that request loads its own model. ``warmup=False`` marks a wake that
        must never warm a model at all (Realtime/speech sessions): it is
        recorded as skipped without creating a task.
        """
        audit_actor = audit_log.current_actor()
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
            # The wake is over, whichever way it went: a failed one is a boot
            # that cost real time too, so both land in the same histogram.
            observe_wake_duration(max(0.0, time.monotonic() - self.last_wake_at))
            if ok:
                self.state = "ready"
                self.ready_since = time.monotonic()
                self.wakes += 1
                self.last_wake_duration_s = round(max(0.0, self.ready_since - self.last_wake_at), 3)
                LOG.info("backend ready (cold start %.1fs)", self.last_wake_duration_s)
                if self.cfg.post_wake_check_command:
                    asyncio.create_task(self._run_post_wake_check())
                # Warmup (opt-in, [warmup]): right after waking -> ready, in the
                # background. maybe_start() never awaits and never raises, so the
                # wake verdict and the caller are never held up by it.
                warmup_mgr = getattr(self, "warmup", None)
                if warmup_mgr is not None:
                    try:
                        warmup_mgr.maybe_start(
                            self, wake_model=model,
                            ineligible_reason=None if warmup else "speech_active")
                    except Exception as exc:  # noqa: BLE001 - warmup never fails a wake
                        LOG.warning("warmup start failed: %s", exc)
            else:
                self.state = "asleep"
            # One wake record per actual wake sequence (#456): the early
            # returns above (already ready) are no-ops and stay unaudited,
            # so inference traffic on an awake node never floods the journal.
            self._audit("wake", actor=audit_actor,
                        result="ok" if ok else "failed", model=model)
            return ok

    async def _wake_sequence(self) -> bool:
        self.last_wake_at = time.monotonic()
        if await self.healthy():
            self.consecutive_wake_failures = 0
            return True
        if self.consecutive_wake_failures >= 1:
            LOG.warning("previous wake failed (%d): cycling plug immediately",
                        self.consecutive_wake_failures)
            await self._power_off_plug(reason="wake_cycle")
            await asyncio.sleep(self.cfg.cycle_delay)
            if not await self._power_on(reason="wake_cycle"):
                return False
            ok = await self._poll_until_healthy(time.monotonic() + self.cfg.wake_timeout)
            self.consecutive_wake_failures = 0 if ok else self.consecutive_wake_failures + 1
            return ok

        if not await self._power_on(reason="wake"):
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
        await self._power_off_plug(reason="wake_cycle")
        await asyncio.sleep(self.cfg.cycle_delay)
        if not await self._power_on(reason="wake_cycle"):
            return False
        ok = await self._poll_until_healthy(time.monotonic() + self.cfg.wake_timeout)
        if ok:
            self.consecutive_wake_failures = 0
        return ok

    async def _power_on(self, reason: str = "wake") -> bool:
        if not self.cfg.wake_command:
            self._audit("plug_on", reason=reason, result="failed",
                        detail="wake command not configured")
            raise PowerError("wake.command is not configured")
        if self.last_plug_off_at:
            remaining = self.cfg.cycle_delay - (time.monotonic() - self.last_plug_off_at)
            if remaining > 0:
                LOG.info("plug cut %.1fs ago: waiting %.1fs before power-on",
                         time.monotonic() - self.last_plug_off_at, remaining)
                await asyncio.sleep(remaining)
        try:
            await self._run(self.cfg.wake_command, self.cfg.wake_command_timeout)
        except PowerError as exc:
            LOG.error("wake command failed: %s", exc)
            self._audit("plug_on", reason=reason, result="failed",
                        detail=str(exc)[:300])
            return False
        self._audit("plug_on", reason=reason, result="ok")
        return True

    async def _power_off_plug(self, reason: str = "sleep") -> None:
        # No plug_off_command configured: no plug action happens, so no
        # record either (#456) - the journal traces cuts, not intentions.
        if self.cfg.plug_off_command:
            try:
                await self._run(self.cfg.plug_off_command, self.cfg.wake_command_timeout)
            except PowerError as exc:
                LOG.error("plug-off failed: %s", exc)
                self._audit("plug_off", reason=reason, result="failed",
                            detail=str(exc)[:300])
                raise
            self.last_plug_off_at = time.monotonic()
            self._audit("plug_off", reason=reason, result="ok")


    # -- sleep -------------------------------------------------------------- #
    def _request_since(self, since: float) -> bool:
        """True when the node is needed again: a request is running or arrived.

        Only a high-priority request cancels a shutdown on its own -- a low one is
        refused or deferred while the node is asleep, so it cannot keep it awake.
        """
        return self.active_requests > 0 or self.last_high_request > since

    async def _end_sleep(self, started: float, state: str, *,
                         refresh_idle: bool = False,
                         refresh_ready: bool = True) -> bool:
        """Compare-and-set the outcome of the shutdown sequence we started.

        Returns False when a wake already claimed the state machine, so the two
        sequences never overwrite each other's verdict.
        """
        async with self._lock:
            if self.state != "sleeping" or self._sleep_started_at != started:
                return False
            self.state = state
            now = time.monotonic()
            if refresh_ready and state == "ready":
                self.ready_since = now
            if refresh_idle:
                self.last_real_request = now
            return True

    async def _sleep_cancelled(self, started: float, timeout: float) -> bool:
        """Sleep up to `timeout`, waking early when a request cancels the shutdown."""
        end = time.monotonic() + timeout
        while True:
            left = end - time.monotonic()
            if left <= 0:
                return self._request_since(started)
            await asyncio.sleep(min(SHUTDOWN_WAIT_SLICE_S, left))
            if self._request_since(started):
                return True

    async def _wait_until_down(self, started: float) -> str:
        """Wait for the node to stop answering: 'down', 'up' or 'cancelled'."""
        deadline = time.monotonic() + self.cfg.down_timeout
        while True:
            left = deadline - time.monotonic()
            if left <= 0:
                return "up"
            if not await self.healthy():
                return "down"
            if await self._sleep_cancelled(started, min(2.0, left)):
                return "cancelled"

    async def _wait_plug_off_grace(self, started: float) -> str:
        """Grace before cutting the plug: 'expired', 'answered' or 'cancelled'.

        The wait is sliced instead of one long sleep, so an incoming
        high-priority request cancels the poweroff within half a second rather
        than waiting out the whole grace window.
        """
        deadline = time.monotonic() + self.cfg.plug_off_grace
        while True:
            left = deadline - time.monotonic()
            if left <= 0:
                return "expired"
            if await self._sleep_cancelled(started, min(2.0, left)):
                return "cancelled"
            if await self.healthy():
                return "answered"

    async def _may_cut_plug(self, started: float) -> bool:
        """Take the right to cut the plug, under the same lock as ensure_ready().

        Either the sleep still owns the machine and no request arrived, or the
        verdict is handed back to 'ready' here -- never after the plug is gone.
        """
        async with self._lock:
            if self.state != "sleeping" or self._sleep_started_at != started:
                return False
            if self._request_since(started):
                self.state = "ready"
                self.ready_since = time.monotonic()
                return False
            return True

    async def sleep_backend(self) -> bool:
        # The idle verdict and the request counter are re-read *under* the lock:
        # the monitor decides to sleep from an unlocked snapshot, so a request
        # that parked in between must win over the shutdown.
        async with self._lock:
            if self.state != "ready":
                return False
            if self.active_requests > 0 or not self._idle_expired():
                LOG.info(
                    "idle verdict changed while taking the lock (%d active request(s)), "
                    "not sleeping", self.active_requests,
                )
                return False
            self.state = "sleeping"
            self._sleep_started_at = time.monotonic()
            started = self._sleep_started_at
            # Leaving ready for a shutdown (idle, admin or monitor): drop any
            # in-flight warmup before the sequence starts and before the
            # upstream pool is recycled under its POST.
            warmup = getattr(self, "warmup", None)
            if warmup is not None:
                warmup.cancel("sleep")

        # The sequence itself runs *outside* the lock: it lasts minutes, and
        # ensure_ready()/note_backend_error() must not queue behind it. Every
        # state write below goes back through the lock as a compare-and-set.
        if self.cfg.pre_sleep_command and not await self._run_ok(
                self.cfg.pre_sleep_command, self.cfg.pre_sleep_timeout):
            await self._end_sleep(started, "ready", refresh_idle=True)
            LOG.info("node is in use, shutdown deferred")
            return False
        if self._request_since(started):
            await self._end_sleep(started, "ready", refresh_idle=True)
            LOG.info("request arrived before poweroff; shutdown cancelled")
            return False
        LOG.info("idle %.0fs -> shutting the node down",
                 time.monotonic() - max(self.last_real_request, self.ready_since))
        try:
            if self.cfg.poweroff_command:
                await self._run(self.cfg.poweroff_command, 60)
            verdict = await self._wait_until_down(started)
            if verdict == "cancelled":
                await self._end_sleep(started, "ready", refresh_idle=True)
                LOG.info("request arrived during shutdown; shutdown cancelled, node kept")
                return False
            if verdict == "up":
                LOG.error("node still healthy after %.0fs; NOT cutting the plug",
                          self.cfg.down_timeout)
                await self._end_sleep(started, "ready", refresh_ready=False)
                return False
            down_at = time.monotonic()
            verdict = await self._wait_plug_off_grace(started)
            if verdict == "cancelled":
                await self._end_sleep(started, "ready", refresh_idle=True)
                LOG.info("request arrived %.0fs into the shutdown grace; NOT cutting the plug",
                         time.monotonic() - down_at)
                return False
            if verdict == "answered":
                LOG.warning(
                    "node answered again %.0fs into the shutdown grace; NOT cutting "
                    "the plug (reboot or failed shutdown)",
                    time.monotonic() - down_at,
                )
                await self._end_sleep(started, "ready")
                return False
            if not await self._may_cut_plug(started):
                LOG.info("request claimed the node before plug-off; NOT cutting the plug")
                return False
            await self._power_off_plug(reason="sleep")
            if await self._end_sleep(started, "asleep", refresh_ready=False):
                self.sleeps += 1
                self.speech_running = False
                LOG.info("node unreachable for %.0fs, plug off",
                         time.monotonic() - down_at)
            return True
        except PowerError as exc:
            LOG.error("sleep failed: %s", exc)
            await self._end_sleep(started, "ready" if await self.healthy() else "asleep")
            return False

    # -- background --------------------------------------------------------- #
    async def _set_state(self, state: str, *,
                         expected: str | set[str] | None = None) -> bool:
        """Serialize a monitor transition against sleep and wake.

        The state lock makes each write atomic and the `expected` guard keeps the
        loop from clobbering a state machine that moved under it.
        """
        allowed = {expected} if isinstance(expected, str) else expected
        async with self._lock:
            if allowed is not None and self.state not in allowed:
                return False
            self.state = state
            return True

    def _sleep_stalled(self) -> bool:
        """True when a 'sleeping' state outlived any feasible shutdown sequence."""
        if self.state != "sleeping":
            return False
        budget = self.cfg.down_timeout + self.cfg.plug_off_grace + 60.0
        return (time.monotonic() - self._sleep_started_at) > budget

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
                            if await self._set_state("asleep", expected="ready"):
                                self.speech_running = False
                                warmup = getattr(self, "warmup", None)
                                if warmup is not None:
                                    warmup.cancel("sleep")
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
                    if self.state == "sleeping" and not self._sleep_stalled():
                        # A shutdown owns the state machine until it lands on
                        # asleep/ready; reaping it here would race the sequence.
                        continue
                    if not await self._set_state("asleep", expected={"asleep", "sleeping"}):
                        continue
                    self.asleep_ticks += 1
                    if self.asleep_ticks % 4 == 0 and await self.healthy():
                        LOG.warning("state said asleep but the backend answers -> ready")
                        if await self._set_state("ready", expected={"asleep", "sleeping"}):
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
