"""Maintenance mode for the BC-250 gateway.

The flag is driven by ``POST /admin/maintenance``. It folds into the existing
low-priority admission decision, so the proxy, the batch adapter and the batch
worker all defer through the same path. There is no second scheduler: the
gateway's monitor loop owns expiry, and reads expire lazily as a safety net.

Keep-awake is changed through ``Gateway.set_keep_awake`` -- the same in-memory
override plus atomic flag-file write that ``/admin/keep-awake`` uses -- and the
value seen before maintenance is restored on release and on expiry.
"""

from __future__ import annotations

import logging
import math
import time
from datetime import datetime, timezone
from typing import Any

from fastapi.responses import JSONResponse

DEFAULT_TTL_S = 7200
MAX_TTL_S = 86400

LOG = logging.getLogger("bc250-gateway")


def _iso(ts: float | None) -> str | None:
    if ts is None:
        return None
    return datetime.fromtimestamp(ts, tz=timezone.utc).isoformat().replace("+00:00", "Z")


class MaintenanceState:
    """In-process flag with a monotonic deadline (wall clock for /admin/status)."""

    __slots__ = (
        "enabled", "reason", "enabled_at", "expires_at", "_expires_mono",
        "saved_keep_awake", "deferred_rejects",
    )

    def __init__(self) -> None:
        self.enabled = False
        self.reason = ""
        self.enabled_at: float | None = None
        self.expires_at: float | None = None
        self._expires_mono: float | None = None
        self.saved_keep_awake: bool | None = None
        self.deferred_rejects = 0

    def due(self, now_mono: float | None = None) -> bool:
        if not self.enabled or self._expires_mono is None:
            return False
        now = time.monotonic() if now_mono is None else now_mono
        return now >= self._expires_mono

    def remaining_s(self, now_mono: float | None = None) -> int:
        if not self.enabled or self._expires_mono is None:
            return 0
        now = time.monotonic() if now_mono is None else now_mono
        return max(1, int(math.ceil(self._expires_mono - now)))

    def enable(self, reason: str, ttl_s: float) -> None:
        now_mono = time.monotonic()
        self.enabled = True
        self.reason = reason
        self.enabled_at = time.time()
        self.expires_at = self.enabled_at + ttl_s
        self._expires_mono = now_mono + ttl_s

    def disable(self) -> None:
        self.enabled = False
        self.reason = ""
        self.enabled_at = None
        self.expires_at = None
        self._expires_mono = None
        self.saved_keep_awake = None

    def status(self) -> dict[str, Any]:
        return {
            "enabled": self.enabled,
            "reason": self.reason,
            "enabled_at": _iso(self.enabled_at),
            "expires_at": _iso(self.expires_at),
        }


def deferred_payload(retry_after_s: int, reason: str = "maintenance") -> dict[str, Any]:
    """One error body for every path that defers work."""
    if reason == "maintenance":
        error = {
            "message": "deferred by maintenance mode",
            "type": "maintenance_deferred",
            "retry_after_s": retry_after_s,
        }
    else:
        error = {
            "message": f"low-priority deferred ({reason})",
            "type": "off_peak_deferred",
            "retry_after_s": retry_after_s,
        }
    return {"error": error, "retry_after_s": retry_after_s}


def deferred_response(retry_after_s: int, reason: str = "maintenance",
                      state: str | None = None) -> JSONResponse:
    headers = {"Retry-After": str(retry_after_s)}
    if state is not None:
        headers["x-bc250-state"] = state
    return JSONResponse(
        deferred_payload(retry_after_s, reason),
        status_code=503,
        headers=headers,
    )


def defer_if_maintenance(gw: Any, priority: str | None = None) -> int | None:
    """Refuse a /v1 request while maintenance is active; return retry seconds.

    Call on every path that can wake the card or reach llama-server, BEFORE any
    wake, scheduler ticket or upstream call. Expiry is checked here too, so a
    stale flag restores keep-awake and lets the request through.

    ``low_deferred_rejects`` is bumped only for low-priority work: a high
    request refused by maintenance must not masquerade as an off-peak refusal
    in /admin/status and /metrics. Realtime has no priority, so it counts only
    as a maintenance refusal.
    """
    now = time.monotonic()
    gw.maybe_expire_maintenance(now)
    if not gw.maintenance.enabled:
        return None
    retry_s = gw.maintenance.remaining_s(now)
    gw.maintenance.deferred_rejects += 1
    gw.maintenance_deferred_rejects += 1
    if priority == "low":
        gw.low_deferred_rejects += 1
    LOG.info("maintenance mode deferred a %s request, retry in %ss",
             priority or "realtime", retry_s)
    return retry_s
