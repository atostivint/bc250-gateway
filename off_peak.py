"""Off-peak windows: clock schedule, Home Assistant override, low admission."""
from __future__ import annotations

import logging
import math
import os
import time
from datetime import datetime

from config import is_in_time_windows, seconds_until_next_window

LOG = logging.getLogger("bc250-gateway")

# A low-priority request refused because a Realtime speech session holds the
# card: hint for the client's next try (Hindsight ignores it and retries often,
# the refusal is what matters).
SPEECH_DEFER_RETRY_S = 30


class OffPeakMixin:
    """Decides when low-priority work is allowed; owns the batch windows."""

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
        # A live or starting Realtime speech session owns the audio group:
        # background work must not switch llama-swap back to the chat pack.
        if self.speech_holds_card():
            return False, SPEECH_DEFER_RETRY_S, "speech"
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
