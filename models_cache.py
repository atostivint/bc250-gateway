"""On-disk /v1/models cache and the /v1/models endpoint."""
from __future__ import annotations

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

if TYPE_CHECKING:
    from config import Client
    from gateway import Gateway

LOG = logging.getLogger("bc250-gateway")


class ModelsCacheMixin:
    """Read/write the /v1/models disk cache (served while the node sleeps)."""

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


def install_models(app: FastAPI, gw: Gateway,
                  caller: Callable[[Request], Client | None]) -> None:
    cfg = gw.cfg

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
