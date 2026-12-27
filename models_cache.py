"""On-disk /v1/models cache and the /v1/models endpoint.

``cfg.models_cache`` keeps the last catalog so that /v1/models can still answer
while the node sleeps. Each direction touches a file, so the blocking read and
write go through :func:`asyncio.to_thread`: the disk work happens on a worker
thread, never on the event loop that serves requests.
"""
from __future__ import annotations

import asyncio
import contextlib
import json
import logging
from collections.abc import Callable
from pathlib import Path
from typing import TYPE_CHECKING, Any

import httpx
from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse, Response

from auth import low_wake_refusal
from maintenance import defer_if_maintenance, deferred_response

if TYPE_CHECKING:
    from config import Client
    from gateway import Gateway

LOG = logging.getLogger("bc250-gateway")


def _read_cache_file(path: str) -> dict[str, Any] | None:
    """Read the catalog from disk (blocking: runs on a worker thread)."""
    try:
        return json.loads(Path(path).read_text())
    except Exception:
        return None


def _write_cache_file(path: str, payload: dict[str, Any]) -> None:
    """Atomically write the catalog to disk (blocking: worker thread)."""
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_suffix(".tmp")
    tmp.write_text(json.dumps(payload))
    tmp.replace(p)


def _call_off_loop(fn: Callable[..., Any], *args: Any) -> Any:
    """Run a blocking callable from synchronous code off the event loop.

    ``Gateway.__init__`` loads the cache before any loop exists, so a private
    loop drives the ``asyncio.to_thread`` call and the file I/O lands on a
    worker thread. A synchronous caller that already runs inside a loop cannot
    yield to that loop, so it calls inline instead of waiting on itself.
    """
    try:
        asyncio.get_running_loop()
    except RuntimeError:
        return asyncio.run(asyncio.to_thread(fn, *args))
    return fn(*args)


class ModelsCacheMixin:
    """Read/write the /v1/models disk cache (served while the node sleeps)."""

    # -- small helpers ------------------------------------------------------ #
    def _load_models_cache(self) -> None:
        """Load the cached catalog from disk, off the event loop."""
        self._models_cache = _call_off_loop(_read_cache_file, self.cfg.models_cache)

    async def _store_models_cache(self, payload: dict[str, Any]) -> None:
        """Remember ``payload`` and persist it without blocking the loop."""
        self._models_cache = payload
        try:
            await asyncio.to_thread(_write_cache_file, self.cfg.models_cache, payload)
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


def install_models(app: FastAPI, gw: Gateway,
                  caller: Callable[[Request], Client | None]) -> None:
    cfg = gw.cfg

    # -- OpenAI surface ----------------------------------------------------- #
    def decorate(raw: Any) -> Any:
        cascade = getattr(gw, "cascade", None)
        return cascade.add_virtual_model(raw) if cascade is not None else raw

    @app.get("/v1/models")
    async def models(request: Request) -> Response:
        client = caller(request)
        if client is None:
            return JSONResponse({"error": "unauthorized"}, status_code=401)
        # /v1/models can wake the node when the cache is empty and always
        # reaches llama-server while awake: it obeys maintenance like any
        # other /v1 route.
        retry_s = defer_if_maintenance(gw, client.priority)
        if retry_s is not None:
            return deferred_response(retry_s, state=gw.state)
        if gw.state == "ready":
            try:
                r = await gw._client.get(cfg.backend_url + "/v1/models", timeout=10.0)
                if r.status_code == 200:
                    raw: Any = None
                    with contextlib.suppress(Exception):
                        raw = r.json()
                        await gw._store_models_cache(raw)
                    decorated = decorate(raw) if raw is not None else None
                    if decorated is not None and decorated is not raw:
                        return JSONResponse(decorated, status_code=200)
                    return Response(r.content, status_code=200,
                                    media_type=r.headers.get("content-type", "application/json"))
            except Exception:
                pass
        if gw._models_cache is not None:
            return JSONResponse(decorate(gw._models_cache),
                                headers={"x-bc250-state": gw.state})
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
                raw = r.json()
                await gw._store_models_cache(raw)
                decorated = decorate(raw)
                if decorated is not raw:
                    return JSONResponse(decorated, status_code=200)
                return Response(r.content, status_code=200,
                                media_type=r.headers.get("content-type", "application/json"))
            except Exception as exc:
                return JSONResponse({"error": f"backend error: {exc}"}, status_code=502)
        return JSONResponse({"error": "backend unavailable"}, status_code=503)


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
