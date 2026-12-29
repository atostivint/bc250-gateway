"""Upstream relaying: catch-all proxy route, SSE keep-alive and streaming."""
from __future__ import annotations

import asyncio
import json
import logging
import time
from collections.abc import Callable
from typing import TYPE_CHECKING, Any

import httpx
from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse, Response, StreamingResponse

from auth import low_wake_refusal
from config import apply_reasoning_defaults
from maintenance import defer_if_maintenance, deferred_payload, deferred_response
from power import wake_failure_payload
from scheduler import QueueTimeout, Ticket
from slot_cache import StreamUsageTap, parse_prompt_tokens
from telemetry import (
    RequestTrace,
    observe_ttft,
    observe_upstream_duration,
    record_backend_error,
    record_request,
    resolve_caller,
    status_class,
)

if TYPE_CHECKING:
    from config import Client
    from gateway import Gateway

LOG = logging.getLogger("bc250-gateway")


# headers a proxy must not forward verbatim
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


def sse_error(payload: dict[str, Any]) -> bytes:
    """OpenAI-style error as an SSE event: a cut stream must never look complete."""
    return f"event: error\ndata: {json.dumps(payload)}\n\n".encode()


# A llama-swap model swap takes 20-60s before the first upstream byte, far past
# the read timeout most SDKs use on a stream. Comments keep the SSE socket warm
# without corrupting the body: they start with ':' and clients ignore them.
LOADING_TICK_S = 5.0
LOADING_LABEL = "bc250-loading"


async def _loading_ticks(fut: asyncio.Future, started: float,
                         label: str = LOADING_LABEL):
    """Yield ': <label> Ns' comments for as long as `fut` is still pending.

    Errors raised by `fut` are left in the future: the caller awaits it and
    decides, so a backend failure still reaches the normal error path.
    """
    try:
        while True:
            done, _ = await asyncio.wait({fut}, timeout=LOADING_TICK_S)
            if done:
                return
            yield f": {label} {int(time.monotonic() - started)}s\n\n".encode()
    finally:
        # The client went away mid-wait: drop the pending read, not the stream.
        if not fut.done():
            fut.cancel()


async def _release_upstream(enter: asyncio.Future, cm: Any) -> None:
    """Cancel a pending open, or close the response, exactly once."""
    if not enter.done():
        enter.cancel()
        try:
            await enter
        except asyncio.CancelledError:
            LOG.debug("pending upstream open cancelled on release")
        except (httpx.HTTPError, RuntimeError) as exc:
            LOG.debug("upstream open failed on release: %s", exc)
        return
    if enter.cancelled() or enter.exception() is not None:
        return              # the open itself failed: there is no response to close
    await cm.__aexit__(None, None, None)


def _tracked(gw: Gateway, agen, priority: str = "high",
             trace: RequestTrace | None = None,
             served: dict[str, bool] | None = None,
             model: str | None = None):
    """Keep idle clock refreshed per streamed chunk and release active_requests on exit.

    Closing the generator is also what closes the request for observability: a
    streamed request is only "done" once its last chunk left, so the trace is
    finished here rather than when the response object was handed back.

    ``served`` is the per-request cell ``_stream_upstream`` flips once the
    upstream answered with status < 500: only then do the per-chunk notes count
    as real, so a streamed 5xx or a transport failure never resets the idle
    clock. ``served=None`` (direct callers) keeps the legacy behaviour.
    """
    async def run():
        try:
            async for chunk in agen:
                gw.note_request(priority, real=served is None or served["real"])
                yield chunk
        finally:
            gw.active_requests = max(0, gw.active_requests - 1)
            gw.note_active_model(model, -1)
            gw.note_request(priority, real=served is None or served["real"])
            if trace is not None:
                trace.finish()
    return run()


async def _stream_upstream(gw: Gateway, method: str, url: str, headers: dict[str, str],
                           body: bytes, model: str | None = None,
                           priority: str = "high",
                           trace: RequestTrace | None = None,
                           served: dict[str, bool] | None = None,
                           slot: Any = None):
    """Relay the upstream body, commenting until its first byte lands.

    The wait covers both halves of the TTFT: the response headers (llama-swap
    accepts the socket but answers only once the model is loaded) and the first
    body chunk. Once real bytes flow the comments stop, so the relay is byte for
    byte what the backend sent.

    `slot` (optional, SlotContext) enables auto slot-cache for this exchange:
    a cold model gets its saved prefix restored before the request is opened
    (the same ': bc250-loading' comments keep the SSE socket warm meanwhile),
    and a completed 200 stream feeds after_response(); every other exit aborts.
    All slot-cache work is fail-open and never raises into the relay.
    """
    started = time.monotonic()
    status: int | None = None
    slot_mgr = getattr(gw, "slot_cache", None)
    tap = StreamUsageTap() if (slot is not None and slot_mgr is not None) else None
    slot_finished = slot is None or slot_mgr is None
    if not slot_finished and model:
        epoch = (getattr(gw, "wakes", 0), getattr(gw, "ready_since", 0.0))
        ready = asyncio.ensure_future(slot_mgr.ensure_ready(model, slot, epoch=epoch))
        async for comment in _loading_ticks(ready, started):
            yield comment
        if ready.done() and not ready.cancelled():
            try:
                ready.result()
            except Exception as exc:  # noqa: BLE001 - fail-open by contract
                LOG.debug("slot cache ensure_ready error ignored: %s", exc)
    cm = gw._client.stream(method, url, headers=headers, content=body,
                           timeout=httpx.Timeout(connect=10.0, read=None,
                                                 write=60.0, pool=5.0))
    enter = asyncio.ensure_future(cm.__aenter__())
    failure: httpx.RequestError | None = None

    def finish_slot(ok: bool) -> None:
        nonlocal slot_finished
        if slot_finished or slot is None or slot_mgr is None:
            return
        slot_finished = True
        try:
            if ok:
                slot_mgr.after_response(model, slot,
                                        prompt_tokens=(tap.tokens() if tap is not None else None),
                                        ok=True)
            else:
                slot_mgr.abort(model, slot)
        except Exception as exc:  # noqa: BLE001 - fail-open by contract
            LOG.debug("slot cache stream finish ignored: %s", exc)

    try:
        async for comment in _loading_ticks(enter, started):
            yield comment
        r = enter.result()
        status = r.status_code
        if served is not None and r.status_code < 500:
            # The upstream answered: anything below 500 means it really served
            # the request (a 4xx still counts — the backend processed it), so
            # the idle clock is allowed to move. A 5xx does not.
            served["real"] = True
        if trace is not None:
            trace.note_status(status)
        if r.status_code >= 400:
            finish_slot(False)
            detail = (await r.aread()).decode(errors="replace")
            yield f"event: error\ndata: {json.dumps({'status': r.status_code, 'detail': detail[:2000]})}\n\n".encode()
            return
        # The headers only come back once llama-swap has the model in VRAM: this
        # is the confirmation the queue's affinity waits for.
        if model:
            gw.sched.note_loaded_model(model)
        chunks = r.aiter_raw()
        first = asyncio.ensure_future(chunks.__anext__())
        async for comment in _loading_ticks(first, started):
            yield comment
        # The first upstream body byte: that is the TTFT the client feels.
        ttft = time.monotonic() - started
        observe_ttft(ttft, model=model, priority=priority)
        if trace is not None:
            trace.note_ttft(ttft)
        try:
            first_chunk = first.result()
        except StopAsyncIteration:
            finish_slot(True)
            return
        if tap is not None:
            tap.feed(first_chunk)
        yield first_chunk
        async for chunk in chunks:
            if tap is not None:
                tap.feed(chunk)
            yield chunk
        finish_slot(True)
    except httpx.RequestError as exc:
        failure = exc
    finally:
        if not slot_finished:
            finish_slot(False)
        await _release_upstream(enter, cm)
        # End of the exchange, success or failure: how long the backend held us,
        # and the one admitted request this stream accounts for.
        observe_upstream_duration(time.monotonic() - started, model=model,
                                  status_class=status_class(status))
        record_request(model=model, priority=priority,
                       status_class=status_class(status))
    if failure is None:              # the stream completed: nothing to report
        return
    # Outside the relay: note_backend_error recycles the client, which must not
    # happen while this stream still holds its response.
    record_backend_error(where="stream")
    await gw.note_backend_error(failure, "stream")
    yield f"event: error\ndata: {json.dumps({'detail': f'backend error: {failure}'})}\n\n".encode()


async def _stream_when_ready(gw: Gateway, priority: str, method: str, url: str,
                             headers: dict[str, str], body: bytes,
                             model: str | None = None,
                             trace: RequestTrace | None = None,
                             served: dict[str, bool] | None = None,
                             slot: Any = None):
    """Relay the stream once a slot is held, waking the node single-flight if needed."""
    if gw.state != "ready":
        if priority == "low" and not gw.cfg.low_can_wake:
            yield sse_error(low_wake_refusal())
            return
        async for chunk in _wake_then_stream(gw, method, url, headers, body, model=model,
                                             priority=priority, trace=trace, served=served,
                                             slot=slot):
            yield chunk
        return
    if model and model in gw.cfg.speech_stop_for_models:
        await gw.stop_speech_if_running(f"model {model}")
    async for chunk in _stream_upstream(gw, method, url, headers, body, model=model,
                                        priority=priority, trace=trace, served=served,
                                        slot=slot):
        yield chunk


async def _wake_comments(gw: Gateway, started: float, result: dict[str, bool],
                         model: str | None = None):
    """Emit ': bc250-waking' comments while the machine boots; sets result['ok']."""
    yield b": bc250-waking\n\n"
    wake_task = asyncio.create_task(gw.ensure_ready(model))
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
                             model: str | None = None,
                             trace: RequestTrace | None = None,
                             served: dict[str, bool] | None = None,
                             slot: Any = None):
    """Wait for an admission ticket, keeping the SSE socket warm while parked."""
    if not gw.sched.enabled:
        async for chunk in _stream_when_ready(gw, priority, method, url, headers, body,
                                              model=model, trace=trace, served=served,
                                              slot=slot):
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
    # model= drives both halves of the model-aware queue: the affinity reorder
    # and the per-model slot caps of [queue] model_slots.
    acquire = asyncio.create_task(gw.sched.acquire(priority, model=model))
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
        async for chunk in _stream_when_ready(gw, priority, method, url, headers, body,
                                              model=model, trace=trace, served=served,
                                              slot=slot):
            yield chunk
    finally:
        ticket.release()


async def _wake_then_stream(gw: Gateway, method: str, url: str, headers: dict[str, str],
                            body: bytes, model: str | None = None,
                            priority: str = "high",
                            trace: RequestTrace | None = None,
                            served: dict[str, bool] | None = None,
                            slot: Any = None):
    """Emit SSE comments while the machine boots, then the real stream."""
    started = time.monotonic()
    result: dict[str, bool] = {"ok": False}
    async for chunk in _wake_comments(gw, started, result, model=model):
        yield chunk
    if not result["ok"]:
        yield sse_error({"detail": "BC-250 failed to wake"})
        return
    yield f": bc250-ready {int(time.monotonic() - started)}s\n\n".encode()
    if model and model in gw.cfg.speech_stop_for_models:
        await gw.stop_speech_if_running(f"model {model}")
    async for chunk in _stream_upstream(gw, method, url, headers, body, model=model,
                                        priority=priority, trace=trace, served=served,
                                        slot=slot):
        yield chunk


def install_proxy(app: FastAPI, gw: Gateway,
                  caller: Callable[[Request], Client | None]) -> None:
    cfg = gw.cfg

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

        # Who is calling is settled before any refusal below, so a rejected
        # request is still attributed: the counter, the Loki line and the
        # /admin/status ring buffer each see it exactly once.
        trace = RequestTrace(
            client=resolve_caller(client.name,
                                  request.headers.get("x-bc250-client")),
            path=path,
            priority=client.priority,
            model=req_model,
            stream=want_stream,
        )

        # The catch-all path is exactly what Starlette captured, not a
        # canonical /v1/ URL: "//v1/x" arrives as "/v1/x" and "/V1/x" as
        # "V1/x". Normalise ONLY the prefix tests below; the URL relayed
        # upstream keeps the client's original spelling.
        is_v1 = path.lstrip("/").lower().startswith("v1/")

        priority = client.priority
        if priority == "high" and is_v1:
            hdr_prio = request.headers.get("x-bc250-priority", "").strip().lower()
            if hdr_prio == "low" or (req_model and req_model in cfg.low_models and hdr_prio != "high"):
                priority = "low"
        trace.priority = priority

        # Maintenance stops ALL inference, not only low-priority work. This
        # gate sits before model lookup, no-wake, admission, wake and every
        # upstream call, so nothing can touch the card during the window.
        if is_v1:
            retry_s = defer_if_maintenance(gw, priority)
            if retry_s is not None:
                trace.finish(503)
                return deferred_response(retry_s, "maintenance", gw.state)

        cascade_mgr = getattr(gw, "cascade", None)
        cascade_chat = path.lstrip("/").lower() == "v1/chat/completions"
        cascade_hit = bool(cascade_mgr is not None and cascade_chat
                           and cascade_mgr.is_alias(req_model))

        if (
            is_v1
            and req_model
            and not cascade_hit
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
            trace.finish(404)
            return JSONResponse(
                {"error": {"message": f"no router for requested model: {req_model}",
                           "type": "invalid_request_error", "param": "model",
                           "code": "model_not_found"}},
                status_code=404,
                headers={"x-bc250-state": gw.state},
            )

        no_wake = request.headers.get("x-bc250-no-wake", "").strip().lower() in {"1", "true", "yes"}
        if is_v1 and no_wake and gw.state != "ready":
            gw.no_wake_rejects += 1
            trace.finish(503)
            return JSONResponse(
                {"error": {"message": "backend asleep (no-wake requested)",
                           "type": "backend_asleep"}},
                status_code=503,
                headers={"x-bc250-state": gw.state},
            )

        if priority == "low" and is_v1:
            allowed, retry_s, reason = await gw.check_low_admission()
            if not allowed:
                gw.low_deferred_rejects += 1
                LOG.info("low-priority request deferred (%s), retry in %ss", reason, retry_s)
                if reason == "maintenance":
                    gw.maintenance.deferred_rejects += 1
                    gw.maintenance_deferred_rejects += 1
                trace.finish(503)
                return JSONResponse(
                    deferred_payload(retry_s, reason),
                    status_code=503,
                    headers={"retry-after": str(retry_s), "x-bc250-state": gw.state},
                )

        if apply_reasoning_defaults(gw.cfg, path, payload):
            body = json.dumps(payload, ensure_ascii=False, separators=(",", ":")).encode()

        # Cascade routing (opt-in, fail-open): only the virtual alias on
        # /v1/chat/completions takes part. A "cascade" plan keeps a custom
        # two-level exchange below; a "direct_heavy" plan rewrites the body
        # model to the heavy model BEFORE admission so queue, wake, slot-cache
        # and relay stay on the normal path. Any router failure falls back to
        # that same heavy rewrite.
        cascade_plan = None
        cascade_direct_reason: str | None = None
        if cascade_hit and cascade_mgr is not None:
            try:
                fast_hot = False
                if cascade_mgr.needs_hot(payload, stream=want_stream):
                    try:
                        fast_hot = await cascade_mgr.fast_is_hot(gw)
                    except Exception as exc:  # noqa: BLE001 - fail-open
                        LOG.debug("cascade hot probe ignored: %s", exc)
                        fast_hot = False
                plan = cascade_mgr.plan(payload, stream=want_stream, fast_hot=fast_hot)
                if plan.cascade:
                    cascade_plan = plan
                    req_model = plan.fast_model
                else:
                    cascade_direct_reason = plan.reason
                    if isinstance(payload, dict):
                        payload["model"] = plan.heavy_model
                        # [reasoning_defaults] indexed on heavy_model were not
                        # matched while the payload still named the alias.
                        apply_reasoning_defaults(gw.cfg, path, payload)
                        body = json.dumps(payload, ensure_ascii=False,
                                          separators=(",", ":")).encode()
                    req_model = plan.heavy_model
            except Exception as exc:  # noqa: BLE001 - fail-open: plain heavy path
                LOG.warning("cascade planning failed, heavy fallback: %s", exc)
                cascade_plan = None
                cascade_direct_reason = "fail_open"
                try:
                    cascade_mgr.record_fail_open()
                    heavy = cascade_mgr.heavy_model
                except Exception:  # noqa: BLE001
                    heavy = ""
                if isinstance(payload, dict) and heavy:
                    payload["model"] = heavy
                    apply_reasoning_defaults(gw.cfg, path, payload)
                    body = json.dumps(payload, ensure_ascii=False,
                                      separators=(",", ":")).encode()
                    req_model = heavy

        # Warmup (opt-in, fail-open): an admitted user request preempts an
        # in-flight post-wake warmup when it is high priority or targets
        # another model. A no-op when no warmup is running.
        warmup_mgr = getattr(gw, "warmup", None)
        if warmup_mgr is not None:
            try:
                warmup_mgr.on_request(req_model, priority)
            except Exception as exc:  # noqa: BLE001 - fail-open by contract
                LOG.debug("warmup on_request ignored: %s", exc)

        # Auto slot-cache (opt-in, fail-open): the context is only a
        # fingerprint + counters, no I/O happens here. None for every path,
        # endpoint or config that does not take part. A cascade plan skips it:
        # the served model is only known after validation, and a slot saved
        # under the alias would be unusable upstream.
        slot_mgr = getattr(gw, "slot_cache", None)
        slot = None
        if slot_mgr is not None and cascade_plan is None:
            try:
                slot = slot_mgr.prepare(req_model, path, payload)
            except Exception as exc:  # noqa: BLE001 - fail-open by contract
                LOG.debug("slot cache prepare ignored: %s", exc)
                slot = None

        gw.requests_by_priority[priority] += 1
        # Admission alone is not a served request: the idle clock moves only
        # once the upstream answered < 500 (see the finally below and, for
        # streams, the `served` cell in _stream_upstream). A 5xx, a transport
        # failure or a pre-upstream refusal must not keep the node awake (D5).
        gw.note_request(priority, real=False)
        gw.active_requests += 1
        tracked_model = req_model
        gw.note_active_model(tracked_model, 1)
        handed_to_stream = False
        status: int | None = None
        was_ready_at_entry = (gw.state == "ready")
        try:
            fwd_headers = {k: v for k, v in request.headers.items() if k.lower() not in HOP_HEADERS}
            url = f"{cfg.backend_url}/{path}"
            if request.url.query:
                url += "?" + request.url.query

            if want_stream:
                handed_to_stream = True
                served: dict[str, bool] = {"real": False}
                stream_headers = {"cache-control": "no-cache"}
                if cascade_direct_reason:
                    stream_headers["x-bc250-cascade"] = f"direct:{cascade_direct_reason}"
                if gw.state != "ready":
                    stream_headers["x-bc250-state"] = gw.state
                else:
                    stream_headers["x-bc250-state"] = "ready"
                    stream_headers["x-bc250-wake-ms"] = "0"
                return StreamingResponse(
                    _tracked(gw, _admit_then_stream(gw, priority, request.method, url,
                                                    fwd_headers, body, req_model,
                                                    trace=trace, served=served, slot=slot),
                             priority=priority, trace=trace, served=served, model=tracked_model),
                    media_type="text/event-stream",
                    headers=stream_headers,
                )

            wake_ms = 0
            # Un client low que low_can_wake interdit est refusé tout de suite,
            # sans réveil et sans passer par la file : c'est le contrat historique.
            if priority == "low" and gw.state != "ready" and not cfg.low_can_wake:
                trace.finish(503)
                return JSONResponse(low_wake_refusal(), status_code=503)

            # Le réveil vient APRÈS l'admission, pour les deux priorités : une
            # requête qui finira en QueueTimeout ne doit pas payer un boot à
            # froid ni garder la carte éveillée. Quand la file est active,
            # park_timeout court donc depuis l'admission, pas depuis l'arrivée.
            ticket: Ticket | None = None
            try:
                if gw.sched.enabled:
                    ticket = await gw.sched.acquire(priority, model=req_model)
            except QueueTimeout as exc:
                trace.finish(429)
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
                    trace.finish(503)
                    return JSONResponse(low_wake_refusal(), status_code=503)
                else:
                    t_wake = time.monotonic()
                    ok = await gw.ensure_ready(req_model)
                    wake_ms = int(round((time.monotonic() - t_wake) * 1000))

                if not ok:
                    trace.finish(503)
                    return JSONResponse(wake_failure_payload(gw), status_code=503)

                if req_model and req_model in cfg.speech_stop_for_models:
                    await gw.stop_speech_if_running(f"model {req_model}")

                # Auto slot-cache: the model is loaded and admitted, restore a
                # saved prefix if it is cold BEFORE the completion is relayed.
                # ensure_ready is fail-open and time-bounded by its own config.
                slot_pending = slot is not None and slot_mgr is not None
                try:
                    if slot_pending:
                        try:
                            epoch = (getattr(gw, "wakes", 0), getattr(gw, "ready_since", 0.0))
                            await slot_mgr.ensure_ready(req_model, slot, epoch=epoch)
                        except Exception as exc:  # noqa: BLE001 - fail-open by contract
                            LOG.debug("slot cache ensure_ready ignored: %s", exc)
                    cascade_outcome = None
                    try:
                        if cascade_plan is not None and cascade_mgr is not None:
                            cascade_outcome = await cascade_mgr.execute(
                                gw, cascade_plan, request.method, url, fwd_headers, payload)
                            r = cascade_outcome.response
                        else:
                            r = await gw._client.request(request.method, url, headers=fwd_headers, content=body,
                                                         timeout=httpx.Timeout(600.0, connect=10.0))
                    except httpx.RequestError as exc:
                        record_backend_error(where="proxy")
                        await gw.note_backend_error(exc, "proxy")
                        trace.finish(502)
                        return JSONResponse({"error": {"message": f"backend error: {exc}"}}, status_code=502)
                    status = r.status_code
                    if cascade_outcome is not None:
                        req_model = cascade_outcome.served_model
                    if slot_pending:
                        slot_pending = False
                        try:
                            if 200 <= r.status_code < 300:
                                slot_mgr.after_response(
                                    req_model, slot,
                                    prompt_tokens=parse_prompt_tokens(r.content), ok=True)
                            else:
                                slot_mgr.abort(req_model, slot)
                        except Exception as exc:  # noqa: BLE001 - fail-open by contract
                            LOG.debug("slot cache after_response ignored: %s", exc)
                    out_headers = {k: v for k, v in r.headers.items() if k.lower() not in HOP_HEADERS}
                    if cascade_outcome is not None:
                        out_headers["x-bc250-cascade"] = cascade_outcome.header
                    elif cascade_direct_reason:
                        out_headers["x-bc250-cascade"] = f"direct:{cascade_direct_reason}"
                    if req_model and r.status_code < 400:
                        # A served request means the backend now holds that model in
                        # VRAM: the queue can aim its next admission at it instead of
                        # at whatever it assumed from the previous grant.
                        gw.sched.note_loaded_model(req_model)
                    if is_v1:
                        out_headers["x-bc250-state"] = "ready" if was_ready_at_entry else "woken"
                        out_headers["x-bc250-wake-ms"] = str(wake_ms)
                    return Response(r.content, status_code=r.status_code, headers=out_headers)
                finally:
                    if slot_pending and slot is not None and slot_mgr is not None:
                        try:
                            slot_mgr.abort(req_model, slot)
                        except Exception as exc:  # noqa: BLE001 - fail-open by contract
                            LOG.debug("slot cache abort ignored: %s", exc)
            finally:
                if ticket is not None:
                    ticket.release()
        finally:
            # The idle clock advances only when the upstream really served the
            # request: a response was received with status < 500 (a 4xx counts).
            # 5xx, transport errors (502) and every pre-upstream refusal leave
            # status None or >= 500 and do not reset it (D5).
            gw.note_request(priority, real=status is not None and status < 500)
            if not handed_to_stream:
                record_request(model=req_model, priority=priority,
                               status_class=status_class(status))
                gw.active_requests = max(0, gw.active_requests - 1)
                gw.note_active_model(tracked_model, -1)
                # A streamed request is closed by _tracked once its last chunk
                # left; finish() is idempotent, so an early refusal that already
                # closed the trace is a no-op here.
                trace.finish(status)
