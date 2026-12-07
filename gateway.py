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
import logging
import os
import sys
import time
from pathlib import Path
from typing import Any

import httpx
import uvicorn
from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse, Response

from admin import install_admin, status_payload
from auth import auth_required, known_clients, low_wake_refusal, resolve_client
from batch_api import BatchManager
from batch_api import install as install_batch_api
from config import (
    ANONYMOUS_CLIENT,
    LEGACY_CLIENT,
    MIN_LOW_PARK_TIMEOUT_S,
    Client,
    Config,
    _parse_night_hours,
    _parse_time_windows,
    apply_reasoning_defaults,
    is_in_time_windows,
    seconds_until_next_window,
)
from maintenance import DEFAULT_TTL_S, MAX_TTL_S, MaintenanceState, deferred_payload
from metrics import _render_metrics
from models_cache import ModelsCacheMixin, _prewarm_model, install_models
from off_peak import OffPeakMixin
from power import PowerError, PowerMixin, wake_failure_payload
from proxy import (
    HOP_HEADERS,
    _admit_then_stream,
    _stream_upstream,
    _stream_when_ready,
    _tracked,
    _wake_comments,
    _wake_then_stream,
    install_proxy,
    sse_error,
)
from scheduler import QueueTimeout, Scheduler, Ticket
from speech import SpeechMixin, _bridge_realtime, _wait_for_speech, install_realtime

LOG = logging.getLogger("bc250-gateway")

__all__ = [
    "ANONYMOUS_CLIENT",
    "DEFAULT_TTL_S",
    "HOP_HEADERS",
    "LEGACY_CLIENT",
    "LOG",
    "MAX_TTL_S",
    "MIN_LOW_PARK_TIMEOUT_S",
    "Client",
    "Config",
    "Gateway",
    "MaintenanceState",
    "PowerError",
    "QueueTimeout",
    "Scheduler",
    "Ticket",
    "_admit_then_stream",
    "_bridge_realtime",
    "_parse_night_hours",
    "_parse_time_windows",
    "_prewarm_model",
    "_render_metrics",
    "_stream_upstream",
    "_stream_when_ready",
    "_tracked",
    "_wait_for_speech",
    "_wake_comments",
    "_wake_then_stream",
    "apply_reasoning_defaults",
    "auth_required",
    "build_app",
    "deferred_payload",
    "install_admin",
    "install_models",
    "install_proxy",
    "install_realtime",
    "is_in_time_windows",
    "known_clients",
    "low_wake_refusal",
    "main",
    "resolve_client",
    "seconds_until_next_window",
    "sse_error",
    "status_payload",
    "wake_failure_payload",
]


class Gateway(ModelsCacheMixin, OffPeakMixin, PowerMixin, SpeechMixin):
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

    def note_request(self, priority: str) -> None:
        now = time.monotonic()
        self.last_real_request = now
        if priority == "low":
            self.last_low_request = now
        else:
            self.last_high_request = now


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

    @app.get("/health")
    async def health() -> JSONResponse:
        return JSONResponse({"status": "ok", "backend": gw.state})

    @app.get("/metrics")
    async def metrics() -> Response:
        return Response(
            content=_render_metrics(gw),
            media_type="text/plain; version=0.0.4; charset=utf-8",
        )

    install_admin(app, gw, caller)
    install_models(app, gw, caller)
    install_realtime(app, gw, authorized_headers)

    if cfg.batch_enabled:
        batch_dir = Path(cfg.batch_state_dir) if cfg.batch_state_dir \
            else Path(cfg.models_cache).parent / "batch"
        manager = BatchManager(batch_dir, gw, cfg, caller, apply_reasoning_defaults)
        install_batch_api(app, manager)
        app.state.batch_manager = manager
        LOG.info("batch API enabled, state in %s", batch_dir)

    # Registered last: the catch-all proxy must not shadow the routes above.
    install_proxy(app, gw, caller)

    return app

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
