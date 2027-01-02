"""Admin surface: status, wake/sleep, keep-awake, maintenance, off-peak."""
from __future__ import annotations

import asyncio
import json
import logging
import math
import time
from collections.abc import Callable
from typing import TYPE_CHECKING, Any

from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse

import telemetry
from audit_log import (DEFAULT_EVENTS_LIMIT, actor_label, audit_actor,
                     clamp_limit)
from auth import known_clients
from maintenance import DEFAULT_TTL_S, MAX_TTL_S
from models_cache import _prewarm_model

if TYPE_CHECKING:
    from config import Client
    from gateway import Gateway

LOG = logging.getLogger("bc250-gateway")


def forbidden() -> JSONResponse:
    return JSONResponse({"error": "forbidden", "detail": "high-priority key required"},
                        status_code=403)


async def status_payload(gw: Gateway) -> dict[str, Any]:
    cfg = gw.cfg
    now = time.monotonic()
    gw.maybe_expire_maintenance(now)
    off_peak, off_peak_source = await gw.is_off_peak(now_mono=now)
    low_ok, low_retry_s, low_reason = await gw.check_low_admission(
        now_mono=now, off_peak=(off_peak, off_peak_source))
    caller_state = telemetry.caller_snapshot()
    return {
        "state": gw.state,
        "wakes": gw.wakes,
        "sleeps": gw.sleeps,
        "wake_failures": gw.consecutive_wake_failures,
        "keep_awake": gw.keep_awake(),
        "maintenance": gw.maintenance.status(),
        "active_requests": gw.active_requests,
        "active_speech_sessions": gw.active_speech_sessions,
        "pending_speech_sessions": gw.pending_speech_sessions,
        "speech_holds": gw.speech_holds,
        # Who calls: the ring buffer and the last caller are what the Home
        # Assistant rest: sensor shows, and what explains a node that never
        # sleeps. active_calls is the in-flight count, same as active_requests.
        "active_calls": gw.active_requests,
        "last_caller": caller_state["last_caller"],
        "last_model": caller_state["last_model"],
        "last_request_at": caller_state["last_request_at"],
        "recent_requests": caller_state["recent_requests"],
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
        "slot_cache": gw.slot_cache.snapshot(),
        "cascade": gw.cascade.snapshot(),
        "warmup": gw.warmup.snapshot(),
        "off_peak": off_peak,
        "off_peak_source": off_peak_source,
        "off_peak_override": gw.off_peak_override,
        "low_batch_open": (
            now < gw.low_batch_forced_until
            or (low_ok and low_reason in {"batch_open", "batch_forced"})
        ),
        "low_retry_after_s": low_retry_s,
        "low_deferred_rejects": gw.low_deferred_rejects,
        # Bottleneck digest: same series /metrics exposes, with quantiles.
        "telemetry": telemetry.summary(),
        "clients": known_clients(cfg),
    }


def install_admin(app: FastAPI, gw: Gateway,
                  caller: Callable[[Request], Client | None]) -> None:

    @app.get("/admin/status")
    async def admin_status(request: Request) -> JSONResponse:
        if caller(request) is None:
            return JSONResponse({"error": "unauthorized"}, status_code=401)
        return JSONResponse(await status_payload(gw))

    @app.get("/admin/events")
    async def admin_events(request: Request) -> JSONResponse:
        # Same gate as /admin/status (#456): any authenticated caller;
        # unauthenticated gets 401 before the journal is even opened.
        if caller(request) is None:
            return JSONResponse({"error": "unauthorized"}, status_code=401)
        raw_limit = request.query_params.get("limit", "").strip()
        if raw_limit == "":
            limit = DEFAULT_EVENTS_LIMIT
        else:
            try:
                limit = int(raw_limit)
            except ValueError:
                return JSONResponse({"error": "limit must be an integer"},
                                    status_code=400)
            limit = clamp_limit(limit)
        log = getattr(gw, "audit_log", None)
        events = log.read(limit) if log is not None else []
        return JSONResponse({"events": events, "count": len(events),
                             "limit": limit})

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

        # A targeted admin wake (?model= or {"model": ...}) names its model:
        # the post-wake warmup stands down because this endpoint prewarms it,
        # and an already-running warmup is preempted by this explicit request.
        if model:
            gw.warmup.on_request(model, "high")
        with audit_actor(client):
            ok = await gw.ensure_ready(model or None)
        resp = {**await status_payload(gw), "ok": ok}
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
            off_reason = body.get("reason")
            gw.disable_maintenance(
                actor=actor_label(client),
                reason=off_reason.strip() if isinstance(off_reason, str) else "")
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
        gw.enable_maintenance(reason.strip(), ttl, actor=actor_label(client))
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
        with audit_actor(client):
            ok = await gw.sleep_backend()
        return JSONResponse({**await status_payload(gw), "ok": ok},
                            status_code=200 if ok else 409)
