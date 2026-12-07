"""Backend lifecycle: smart-plug wake, graceful sleep, monitor loop."""
from __future__ import annotations

import asyncio
import logging
import os
import time
from pathlib import Path
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from gateway import Gateway

LOG = logging.getLogger("bc250-gateway")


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
