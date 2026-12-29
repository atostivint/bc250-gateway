"""Post-wake model warmup: pre-load the daily-driver model while the card boots.

Opt-in (``[warmup] enabled = true``, disabled by default, ticket #416). llama-swap
starts empty and loads a model lazily on its first request; on the BC-250's M.2
PCIe 2.0 x2 link (~1 GB/s) that costs 10-25 s of GGUF loading on the first real
request after a wake. Once a wake lands on ``ready`` without a targeted caller,
a single background ``POST /v1/chat/completions`` (``max_tokens = 1``) asks
llama-swap to load the configured model while the node is otherwise idle.

Guarantees:

* never takes an admission slot, never increments ``active_requests`` and never
  moves the idle clock (it is not a user request);
* never blocks or fails a wake: the HTTP call runs in its own task, bounded by
  ``warmup.timeout_s``;
* abandoned as soon as a high-priority request or any request for another model
  arrives (task cancelled; the HTTP request is dropped with it), and never
  retried in a loop: one attempt per wake, a failure is recorded and the next
  wake gets a fresh one;
* never launches a reverse swap: the only upstream call is a completion against
  the warmup model itself (no unload, no slot restore/save).
"""
from __future__ import annotations

import asyncio
import contextlib
import logging
import time
from collections.abc import Callable
from typing import Any

import httpx

LOG = logging.getLogger("bc250-gateway")

# Snapshot states exposed in /admin/status and /metrics.
WARMUP_STATES = ("idle", "in_progress", "done", "skipped", "cancelled", "error")

# Minimal completion: enough to make llama-swap load the model, one token out.
WARMUP_PROMPT = "hi"
WARMUP_MAX_TOKENS = 1


class WarmupManager:
    """One bounded post-wake completion per wake; never on the request path."""

    def __init__(self, cfg: Any, *, mono: Callable[[], float] = time.monotonic,
                 wall: Callable[[], float] = time.time) -> None:
        self.cfg = cfg
        self._mono = mono
        self._wall = wall
        resolver = getattr(cfg, "resolved_warmup_model", None)
        if callable(resolver):
            resolved = resolver()
        else:
            resolved = str(getattr(cfg, "warmup_model", "") or "")
        self._model = str(resolved or "").strip()
        wanted = bool(getattr(cfg, "warmup_enabled", False))
        self.enabled = wanted and bool(self._model)
        if wanted and not self._model:
            LOG.warning("[warmup] enabled = true but no model is configured "
                        "(warmup.model and cascade.fast_model are empty): warmup disabled")
        try:
            timeout = float(getattr(cfg, "warmup_timeout_s", 180.0))
        except (TypeError, ValueError):
            timeout = 180.0
        if not (timeout > 0.0) or timeout == float("inf"):
            timeout = 180.0
        self.timeout_s = timeout
        self.state = "idle"
        self.last_reason = ""
        self.last_error = ""
        self.last_duration_s: float | None = None
        self.last_finished_at: float | None = None
        self._task: asyncio.Task | None = None
        # Every task created and not finished yet, cancelled ones included: a
        # task cancelled at tick N only unwinds its HTTP call at tick N+1, so
        # callers about to close the shared upstream pool must wait for this
        # set to drain, not just for `state != "in_progress"`.
        self._pending: set[asyncio.Task[Any]] = set()
        self._gen = 0
        self._started = 0.0
        self.stats: dict[str, int] = {
            "starts": 0,
            "done": 0,
            "skipped": 0,
            "cancelled": 0,
            "errors": 0,
        }

    @property
    def model(self) -> str | None:
        return self._model or None

    # -- trigger ------------------------------------------------------------- #
    def _skip_reason(self, gw: Any, wake_model: str | None) -> str | None:
        """Why this wake must not warm anything (None = go)."""
        maintenance = getattr(gw, "maintenance", None)
        if maintenance is not None and getattr(maintenance, "enabled", False):
            return "maintenance"
        if wake_model:
            # The caller named a model: that request (or /admin/wake?model=)
            # loads it itself, and warming another one would fight it.
            return "wake_targeted"
        if (getattr(gw, "active_speech_sessions", 0) or 0) > 0 or getattr(gw, "speech_running", False):
            return "speech_active"
        active = getattr(gw, "active_models", None) or {}
        if any(count > 0 for model, count in active.items() if model != self._model):
            return "other_model_active"
        # A request is being served/queued but its model is untracked: stay safe.
        if (getattr(gw, "active_requests", 0) or 0) > 0 and not any(
                count > 0 for count in active.values()):
            return "other_request_active"
        return None

    def maybe_start(self, gw: Any, wake_model: str | None = None, *,
                    ineligible_reason: str | None = None) -> bool:
        """Start the post-wake warmup if this wake is eligible; never raises.

        ``ineligible_reason`` marks a wake that must never warm anything without
        even creating a task (e.g. a Realtime/speech wake: ``speech_active``),
        so the snapshot records a clean ``skipped`` instead of a task that had
        to be cancelled on the next tick.
        """
        if not self.enabled:
            return False
        if self.state == "in_progress":
            if ineligible_reason is not None:
                return self.cancel(ineligible_reason)
            return False
        if any(not task.done() for task in self._pending):
            # A previous (cancelled) warmup is still unwinding its HTTP call:
            # never stack a second task on top of it.
            return False
        if ineligible_reason is not None:
            skip = ineligible_reason
        else:
            try:
                skip = self._skip_reason(gw, wake_model)
            except Exception as exc:  # noqa: BLE001 - warmup never breaks a wake
                LOG.debug("warmup eligibility check failed: %s", exc)
                skip = "check_failed"
        if skip is not None:
            self.state = "skipped"
            self.last_reason = skip
            self.last_error = ""
            self.last_duration_s = None
            self.last_finished_at = self._now_wall()
            self.stats["skipped"] += 1
            LOG.info("warmup skipped (%s) model=%s wake_model=%s",
                     skip, self._model, wake_model or "-")
            return False
        try:
            loop = asyncio.get_running_loop()
        except RuntimeError:
            self.state = "error"
            self.last_reason = "no_event_loop"
            self.last_error = "no running event loop"
            self.last_finished_at = self._now_wall()
            self.stats["errors"] += 1
            return False
        self._gen += 1
        gen = self._gen
        self.state = "in_progress"
        self.last_reason = "wake_ready"
        self.last_error = ""
        self.last_duration_s = None
        self.last_finished_at = None
        self._started = self._mono()
        self.stats["starts"] += 1
        task = loop.create_task(self._run(gw, gen))
        self._task = task
        self._pending.add(task)
        task.add_done_callback(self._on_task_done)
        LOG.info("warmup started model=%s timeout=%.0fs", self._model, self.timeout_s)
        return True

    def _on_task_done(self, task: asyncio.Task[Any]) -> None:
        self._pending.discard(task)
        if self._task is task:
            self._task = None

    # -- cancellation -------------------------------------------------------- #
    def on_request(self, model: str | None, priority: str = "high") -> bool:
        """A user request entered the gateway; abandon an in-flight warmup.

        High-priority work always preempts the warmup. Any request naming a
        different model (or no model at all) preempts it too, because letting
        the warmup finish could force a swap before that request is served.
        """
        if self.state != "in_progress":
            return False
        if priority == "high":
            return self.cancel("high_priority_request")
        if model != self._model:
            return self.cancel("other_model_request")
        return False

    def cancel(self, reason: str) -> bool:
        if self.state != "in_progress":
            return False
        task = self._task
        self._gen += 1
        self.stats["cancelled"] += 1
        self._record("cancelled", reason=reason)
        if task is not None and not task.done():
            task.cancel()
        LOG.info("warmup cancelled model=%s reason=%s", self._model, reason)
        return True

    # -- worker -------------------------------------------------------------- #
    async def _run(self, gw: Any, gen: int) -> None:
        base = str(getattr(gw.cfg, "backend_url", "") or "").rstrip("/")
        url = f"{base}/v1/chat/completions"
        payload = {
            "model": self._model,
            "messages": [{"role": "user", "content": WARMUP_PROMPT}],
            "max_tokens": WARMUP_MAX_TOKENS,
            "stream": False,
        }
        try:
            response = await asyncio.wait_for(
                gw._client.post(
                    url, json=payload,
                    timeout=httpx.Timeout(self.timeout_s,
                                          connect=min(10.0, self.timeout_s)),
                ),
                timeout=self.timeout_s + 0.5,
            )
        except asyncio.CancelledError:
            if gen == self._gen:
                # Cancelled from outside without going through cancel().
                self._gen += 1
                self.stats["cancelled"] += 1
                self._record("cancelled", reason="cancelled")
                LOG.info("warmup cancelled (task) model=%s", self._model)
            raise
        except (asyncio.TimeoutError, httpx.TimeoutException):
            if gen != self._gen:
                return
            self.stats["errors"] += 1
            self._record("error", reason="timeout",
                         error=f"timeout after {self.timeout_s:g}s")
            LOG.warning("warmup timeout model=%s after %gs", self._model, self.timeout_s)
            return
        except Exception as exc:  # noqa: BLE001 - warmup never raises into the caller
            if gen != self._gen:
                return
            self.stats["errors"] += 1
            self._record("error", reason="transport_error",
                         error=f"{exc.__class__.__name__}: {exc}")
            LOG.warning("warmup failed model=%s: %s", self._model, exc)
            return
        if gen != self._gen:
            return
        status = int(getattr(response, "status_code", 0) or 0)
        if status == 200:
            self.stats["done"] += 1
            self._record("done", reason="ok")
            LOG.info("warmup done model=%s in %.1fs", self._model,
                     self.last_duration_s or 0.0)
            try:
                # The backend just confirmed this model holds VRAM: let the
                # queue's affinity aim at it instead of guessing.
                gw.sched.note_loaded_model(self._model)
            except Exception as exc:  # noqa: BLE001 - diagnostics only
                LOG.debug("warmup loaded-model note ignored: %s", exc)
        else:
            self.stats["errors"] += 1
            self._record("error", reason="status_error", error=f"status {status}")
            LOG.warning("warmup model=%s -> status %s", self._model, status)

    def _now_wall(self) -> float:
        try:
            return round(float(self._wall()), 3)
        except Exception:  # noqa: BLE001 - clock injection never breaks a record
            return 0.0

    def _record(self, state: str, *, reason: str = "", error: str = "") -> None:
        # The task reference is kept until the task is really done (see
        # _on_task_done): recording a state is not proof its HTTP call has
        # finished unwinding.
        self.state = state
        self.last_reason = reason
        self.last_error = error
        self.last_duration_s = round(max(0.0, self._mono() - self._started), 3)
        self.last_finished_at = self._now_wall()

    # -- shutdown / observability -------------------------------------------- #
    async def close(self, reason: str = "shutdown") -> None:
        """Cancel an in-flight warmup (``reason``) and wait for its task to end.

        Waits for every task still tracked in ``_pending``, cancelled ones
        included, so a caller can safely close the upstream client the warmup
        was using. Never raises.
        """
        if self.state == "in_progress":
            self.cancel(reason)
        pending = [task for task in self._pending if not task.done()]
        if self._task is not None and self._task.done():
            self._task = None
        if pending:
            with contextlib.suppress(asyncio.CancelledError, Exception):
                await asyncio.gather(*pending, return_exceptions=True)
            for task in pending:
                if self._task is task:
                    self._task = None
                self._pending.discard(task)

    def snapshot(self) -> dict[str, Any]:
        """Small JSON-safe view for /admin/status."""
        out: dict[str, Any] = {
            "enabled": self.enabled,
            "model": self.model,
            "state": self.state,
            "timeout_s": self.timeout_s,
            "last_reason": self.last_reason or None,
            "last_error": self.last_error or None,
            "last_duration_s": self.last_duration_s,
            "last_finished_at": self.last_finished_at,
            "stats": dict(self.stats),
        }
        if self.state == "in_progress":
            out["elapsed_s"] = round(max(0.0, self._mono() - self._started), 3)
        return out
