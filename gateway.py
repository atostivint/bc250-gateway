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
from audit_log import AuditLog, resolve_audit_path
from auth import auth_required, known_clients, low_wake_refusal, resolve_client
from batch_api import BatchManager
from batch_api import install as install_batch_api
from cascade import CascadeManager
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
from slot_cache import SlotCacheManager
from speech import (SpeechMixin, _bridge_realtime, _wait_for_speech, install_lfm3_realtime,
                    install_realtime)
from telemetry import record_auth_reject
from warmup import WarmupManager

LOG = logging.getLogger("bc250-gateway")

# Bounded keep-alive pool for the single upstream (llama-swap / llama-server).
# Non-zero on purpose: during a model swap the gateway hammers /health and
# /v1/models for 20-60s, and a cold TCP handshake per probe is pure latency on
# a box that is already busy loading weights. The pool stays small and the
# idle sockets expire quickly so a swapped-away backend cannot pin descriptors
# here; the pool is additionally recycled by recycle_upstream_client().
UPSTREAM_KEEPALIVE_CONNECTIONS = 8
UPSTREAM_KEEPALIVE_EXPIRY_S = 30.0
UPSTREAM_MAX_CONNECTIONS = 64


def build_upstream_client() -> httpx.AsyncClient:
    """One pooled client for every upstream call (probes, proxy, batch, speech)."""
    return httpx.AsyncClient(
        timeout=httpx.Timeout(connect=5.0, read=None, write=60.0, pool=5.0),
        limits=httpx.Limits(
            max_connections=UPSTREAM_MAX_CONNECTIONS,
            max_keepalive_connections=UPSTREAM_KEEPALIVE_CONNECTIONS,
            keepalive_expiry=UPSTREAM_KEEPALIVE_EXPIRY_S,
        ),
        trust_env=False,
    )


__all__ = [
    "ANONYMOUS_CLIENT",
    "DEFAULT_TTL_S",
    "HOP_HEADERS",
    "LEGACY_CLIENT",
    "LOG",
    "MAX_TTL_S",
    "MIN_LOW_PARK_TIMEOUT_S",
    "UPSTREAM_KEEPALIVE_CONNECTIONS",
    "UPSTREAM_KEEPALIVE_EXPIRY_S",
    "UPSTREAM_MAX_CONNECTIONS",
    "AuditLog",
    "Client",
    "Config",
    "Gateway",
    "MaintenanceState",
    "PowerError",
    "QueueTimeout",
    "Scheduler",
    "SlotCacheManager",
    "Ticket",
    "WarmupManager",
    "_admit_then_stream",
    "_bridge_realtime",
    "_parse_night_hours",
    "_parse_time_windows",
    "_prewarm_model",
    "_render_metrics",
    "_shutdown_app",
    "_stream_upstream",
    "_stream_when_ready",
    "_tracked",
    "_wait_for_speech",
    "_wake_comments",
    "_wake_then_stream",
    "apply_reasoning_defaults",
    "auth_required",
    "build_app",
    "build_upstream_client",
    "deferred_payload",
    "flush_batch_store",
    "install_admin",
    "install_lfm3_realtime",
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
        # Models of the requests currently in flight or parked: the post-wake
        # warmup only starts when none of them targets another model.
        self.active_models: dict[str | None, int] = {}
        self.active_speech_sessions = 0
        # Realtime sessions (speech bridge or LFM3) from their first await to
        # their last: they reserve the audio group while a low-priority batch
        # would otherwise switch llama-swap back to the chat pack.
        self.speech_holds = 0
        # Speech-server bridges still waiting for the server to listen; the
        # speech server must never be stopped or reaped while one is pending.
        self.pending_speech_sessions = 0
        self.last_speech_preempt_at = 0.0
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
        # Journal d'audit persistant (#456, voir audit_log.py). Les secrets
        # configures sont transmis pour etre expurges de tout champ libre;
        # l'acteur journalise reste un nom d'affichage, jamais une cle.
        self.audit_log = AuditLog(
            resolve_audit_path(cfg),
            enabled=bool(getattr(cfg, "audit_enabled", True)),
            max_bytes=getattr(cfg, "audit_log_max_bytes", 1_000_000),
            max_lines=getattr(cfg, "audit_log_max_lines", 10_000),
            backups=getattr(cfg, "audit_log_backups", 2),
            secrets=[cfg.api_key, *[c.key for c in cfg.clients]],
        )
        self._lock = asyncio.Lock()
        self._speech_lock = asyncio.Lock()
        # from_config() rather than the bare constructor: [queue] model_affinity,
        # affinity_max_skips and model_slots are read there, and a scheduler built
        # without them silently ignores the whole model-aware admission.
        self.sched = Scheduler.from_config(cfg)
        # The queue must not hand a low slot to background work while a
        # Realtime speech session is pending or active (same rule as
        # check_low_admission, for tickets parked before the call arrived).
        self.sched.low_hold = self.speech_holds_card
        # Auto slot-cache (opt-in, [slot_cache]) : save/restore des prefixes
        # systeme + tools a travers les swaps llama-swap. Desactive par defaut.
        self.slot_cache = SlotCacheManager(cfg)
        # Routage en cascade (opt-in, [cascade]) : alias virtuel -> pack rapide
        # deja charge -> escalade deterministe vers le modele lourd.
        self.cascade = CascadeManager(cfg)
        # Warmup au reveil (opt-in, [warmup]) : pre-charge le modele daily-driver
        # des que la carte passe ready sans requete ciblee. Desactive par defaut.
        self.warmup = WarmupManager(cfg)
        self._models_cache: dict[str, Any] | None = None
        self._client: httpx.AsyncClient = build_upstream_client()
        self._load_models_cache()

    # -- upstream pool ------------------------------------------------------- #
    def new_upstream_client(self) -> httpx.AsyncClient:
        """Factory for a pooled upstream client (overridable in tests)."""
        return build_upstream_client()

    async def recycle_upstream_client(self, reason: str) -> httpx.AsyncClient:
        """Replace the pooled upstream client and close the old pool explicitly.

        llama-swap tears the backend down between models and sleep_backend()
        powers the node off, so every socket still sitting in the pool points
        at a connection that will never answer again. Reusing one costs a full
        request timeout before the proxy falls back to a fresh connect, which
        is exactly the stall keep-alive is supposed to remove: drop the pool
        instead of trusting it.

        The replacement is installed before the old pool is closed, so in-flight
        requests keep a live client object while their sockets are torn down.
        """
        old = self._client
        self._client = self.new_upstream_client()
        try:
            await old.aclose()
        except (httpx.HTTPError, OSError, RuntimeError) as exc:
            LOG.debug("upstream pool close after %s failed: %s", reason, exc)
        LOG.info("upstream keep-alive pool recycled (%s)", reason)
        return old

    async def note_backend_error(self, exc: Exception, where: str) -> None:
        """Attribute the transport error to the node, then drop the pool.

        PowerMixin owns the state decision (probe /health before believing the
        node is gone); this override only adds the recycle, so a node that
        answers again is never reached through the sockets that just failed.
        """
        try:
            await super().note_backend_error(exc, where)
        finally:
            # PowerMixin may have cancelled the warmup (state asleep); if the
            # node still answers, the warmup shares the pool about to be
            # dropped, so cancel it too. Either way, wait until its task has
            # really ended before closing the client under it.
            warmup = getattr(self, "warmup", None)
            if warmup is not None:
                try:
                    await warmup.close("backend_error")
                except Exception as close_exc:  # noqa: BLE001 - close never blocks the recycle
                    LOG.debug("warmup close after backend error ignored: %s", close_exc)
            await self.recycle_upstream_client(f"backend error in {where}")

    async def sleep_backend(self) -> bool:
        """Power the node down, then discard the sockets that pointed at it."""
        try:
            return await super().sleep_backend()
        finally:
            # PowerMixin.sleep_backend() cancels the warmup when the shutdown
            # claims the state machine. The pool is recycled unconditionally on
            # the way out, so wait for the cancelled task to finish unwinding
            # its HTTP call first (and cancel one still running if the shutdown
            # was refused for another reason).
            warmup = getattr(self, "warmup", None)
            if warmup is not None:
                try:
                    await warmup.close("sleep")
                except Exception as exc:  # noqa: BLE001 - close never blocks sleep
                    LOG.debug("warmup close after sleep ignored: %s", exc)
            await self.recycle_upstream_client("sleep")

    def note_active_model(self, model: str | None, delta: int) -> None:
        """Track the models of in-flight requests (warmup eligibility)."""
        count = self.active_models.get(model, 0) + delta
        if count > 0:
            self.active_models[model] = count
        else:
            self.active_models.pop(model, None)

    def note_request(self, priority: str, real: bool = True) -> None:
        """Account an admitted request; only a served one moves the idle clock.

        ``real=False`` keeps the per-priority timestamps (last_high/last_low)
        but leaves ``last_real_request`` untouched: the idle clock must only
        advance when the upstream actually served the request, i.e. a response
        was received with status < 500. An upstream 5xx, a transport failure
        before any generation, or a refusal before the upstream call are not
        real requests and must not keep the node awake (D5).
        """
        now = time.monotonic()
        if real:
            self.last_real_request = now
        if priority == "low":
            self.last_low_request = now
        else:
            self.last_high_request = now


# --------------------------------------------------------------------------- #
# shutdown
# --------------------------------------------------------------------------- #
async def flush_batch_store(app: FastAPI) -> None:
    """Publish the last batch snapshot before the process goes away.

    The store writes metadata in a coalescing background task, so the newest
    snapshot of a batch may still be in flight at shutdown. A failure here must
    never take the shutdown down with it: the files on disk are the operator's
    only record of a lot, but crashing on the way out is worse.
    """
    manager = getattr(app.state, "batch_manager", None)
    if manager is None:
        return
    try:
        await manager.flush_store()
        LOG.info("batch store flushed on shutdown")
    except Exception as exc:  # noqa: BLE001 - shutdown never crashes on a flush
        LOG.warning("batch store flush on shutdown failed: %s", exc)


async def _shutdown_app(app: FastAPI, gw: Gateway) -> None:
    """Everything the FastAPI shutdown event does, in order."""
    task = getattr(app.state, "monitor", None)
    if task:
        task.cancel()
    await gw.warmup.close()
    await flush_batch_store(app)
    await gw.slot_cache.close()
    await gw.recycle_upstream_client("shutdown")

# --------------------------------------------------------------------------- #
# app
# --------------------------------------------------------------------------- #
def build_app(gw: Gateway) -> FastAPI:
    cfg = gw.cfg
    app = FastAPI(title="bc250-gateway", docs_url=None, redoc_url=None, openapi_url=None)

    def caller(request: Request) -> Client | None:
        client = resolve_client(cfg, request.headers.get("authorization", ""))
        if client is None:
            # Every HTTP surface (proxy, models cache, batch API, admin) resolves
            # through this one closure, so each refusal is counted and logged
            # here, before any caller or credential material is attributed.
            record_auth_reject(method=request.method,
                               path=request.url.path.lstrip("/"))
        return client

    def resolve_ws_client(headers: Any) -> Client | None:
        return resolve_client(cfg, headers.get("authorization", ""))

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
    install_realtime(app, gw, resolve_ws_client)
    install_lfm3_realtime(app, gw, resolve_ws_client)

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
        await _shutdown_app(app, gw)

    LOG.info("listening on %s:%s -> %s", cfg.listen, cfg.port, cfg.backend_url)
    uvicorn.run(app, host=cfg.listen, port=cfg.port, log_level="warning", access_log=False)
    return 0


if __name__ == "__main__":
    sys.exit(main())
