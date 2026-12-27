"""Auto slot-cache manager: persist Hermes system+tools prefix KV across swaps.

llama-server runs with `--slot-save-path` but never receives
`/slots/<id>?action=save|restore`: the cache directory stays empty and every
llama-swap swap pays the full prefill again. This module derives a stable
fingerprint from the system/developer messages and the tool definitions of a
chat request (never the user content), saves the slot KV after a successful
turn once the prompt is large enough, and restores it after a cold reload
before the next chat completion is relayed.

Design rules:

* **opt-in** - disabled unless `[slot_cache] enabled = true` AND
  `slot_save_path` is set (the same path llama-server got on its command
  line);
* **fail-open** - every backend call has a short hard timeout and every error
  is logged and swallowed: a request is never failed or parked because the
  cache did not answer;
* **local or remote bookkeeping** - when `slot_save_path` is visible as a
  directory from the gateway process (same host / mounted volume) the
  directory is authoritative: files are stat'ed, LRU eviction unlinks them.
  When it is not visible (gateway pod in k3s, llama-swap on the card) a
  persistent index records what was saved (`n_written` from the llama-server
  reply) and eviction drops the entry; physical deletion then needs
  `evict_command` (an argv template, e.g. an ssh rm) or the card's own
  systemd-tmpfiles TTL.
"""
from __future__ import annotations

import asyncio
import hashlib
import json
import logging
import math
import os
import re
import time
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any
from urllib.parse import quote

import httpx

LOG = logging.getLogger("bc250-gateway")

DEFAULT_URL_TEMPLATE = "{backend_url}/upstream/{model}/slots/{slot}"
STATE_VERSION = 1
_SAFE_MODEL_RE = re.compile(r"[^A-Za-z0-9._-]+")
_HASH_LEN = 12


def _canonical(value: Any) -> str:
    """Stable JSON for hashing: dict key order must never change the hash."""
    return json.dumps(value, sort_keys=True, separators=(",", ":"),
                      ensure_ascii=False, default=str)


def sanitize_model_name(model: str) -> str:
    """Model id as it appears in a cache filename: [A-Za-z0-9._-], short.

    Runs of dots are collapsed so the result can never contain "..".
    """
    safe = _SAFE_MODEL_RE.sub("_", str(model))
    safe = re.sub(r"\.{2,}", ".", safe).strip("._-")
    return (safe[:64].rstrip("._-") or "model")


def system_and_tools(payload: Any) -> tuple[list[dict[str, Any]], Any] | None:
    """Extract the stable prefix of an OpenAI chat-completions request.

    Only `system`/`developer` messages and the `tools` definitions take
    part. User, assistant and tool-result messages are deliberately ignored:
    they change on every turn and must not move the fingerprint.
    """
    if not isinstance(payload, dict):
        return None
    messages = payload.get("messages")
    if not isinstance(messages, list):
        return None
    system: list[dict[str, Any]] = []
    for msg in messages:
        if not isinstance(msg, dict):
            continue
        role = str(msg.get("role", "")).lower()
        if role in {"system", "developer"}:
            system.append({"role": role, "content": msg.get("content")})
    tools = payload.get("tools")
    if not isinstance(tools, list) or not tools:
        tools = None
    if not system and tools is None:
        return None
    return system, tools


def prefix_fingerprint(model: str, payload: Any) -> str | None:
    """sha256[:12] of (model, system messages, tools); None without a prefix."""
    parts = system_and_tools(payload)
    if parts is None or not model:
        return None
    system, tools = parts
    material = {"model": model, "system": system, "tools": tools}
    digest = hashlib.sha256(_canonical(material).encode("utf-8")).hexdigest()
    return digest[:_HASH_LEN]


@dataclass(frozen=True)
class SlotPrefix:
    model: str
    prefix_hash: str
    filename: str
    estimated_prompt_tokens: int


def extract_prefix(model: str, payload: Any) -> SlotPrefix | None:
    """Stable prefix identity + cache filename for one chat request."""
    if not isinstance(model, str) or not model:
        return None
    prefix_hash = prefix_fingerprint(model, payload)
    if prefix_hash is None:
        return None
    filename = f"gw-{sanitize_model_name(model)}-{prefix_hash}.bin"
    return SlotPrefix(model=model, prefix_hash=prefix_hash, filename=filename,
                      estimated_prompt_tokens=estimate_prompt_tokens(payload))


def estimate_prompt_tokens(payload: Any) -> int:
    """Rough prompt size (chars / 4) used when the backend gave no usage."""
    if not isinstance(payload, dict):
        return 0
    chars = 0
    messages = payload.get("messages")
    if isinstance(messages, list):
        for msg in messages:
            if not isinstance(msg, dict):
                continue
            content = msg.get("content")
            if isinstance(content, str):
                chars += len(content)
            elif isinstance(content, list):
                for part in content:
                    if isinstance(part, dict) and isinstance(part.get("text"), str):
                        chars += len(part["text"])
                    elif isinstance(part, str):
                        chars += len(part)
            tool_calls = msg.get("tool_calls")
            if tool_calls:
                chars += len(_canonical(tool_calls))
    tools = payload.get("tools")
    if tools:
        chars += len(_canonical(tools))
    if chars <= 0:
        return 0
    return max(1, math.ceil(chars / 4))


def parse_prompt_tokens(body: bytes | str | None) -> int | None:
    """`usage.prompt_tokens` (or llama-server `timings.prompt_n`) of a JSON reply."""
    if not body:
        return None
    try:
        data = json.loads(body)
    except (ValueError, TypeError):
        return None
    if not isinstance(data, dict):
        return None
    usage = data.get("usage")
    if isinstance(usage, dict):
        value = usage.get("prompt_tokens")
        if isinstance(value, (int, float)) and value > 0:
            return int(value)
    timings = data.get("timings")
    if isinstance(timings, dict):
        value = timings.get("prompt_n")
        if isinstance(value, (int, float)) and value > 0:
            return int(value)
    return None


class StreamUsageTap:
    """Bounded scanner for real usage counters inside an SSE chat stream.

    Only complete `data:` lines whose JSON root carries a `usage` or
    `timings` object are trusted (`usage.prompt_tokens` first, then
    `timings.prompt_n`). Generated content, tool-call arguments or any other
    field that happens to spell `"prompt_tokens"` inside `choices[].delta` is
    never matched. Bytes pass through untouched; a bounded carry buffer keeps
    the tail of an incomplete line so a field split across two chunks is
    parsed once its line completes.
    """

    _MAX_CARRY = 65536

    def __init__(self) -> None:
        self._carry = ""
        self.prompt_tokens: int | None = None

    def _handle_line(self, line: str) -> None:
        line = line.rstrip("\r").strip()
        if not line.startswith("data:"):
            return
        payload = line[5:].strip()
        if not payload or payload == "[DONE]" or not payload.startswith("{"):
            return
        try:
            data = json.loads(payload)
        except (ValueError, TypeError):
            return
        if not isinstance(data, dict):
            return
        usage = data.get("usage")
        if isinstance(usage, dict):
            value = usage.get("prompt_tokens")
            if isinstance(value, (int, float)) and not isinstance(value, bool) and value > 0:
                self.prompt_tokens = int(value)
                return
        timings = data.get("timings")
        if isinstance(timings, dict):
            value = timings.get("prompt_n")
            if isinstance(value, (int, float)) and not isinstance(value, bool) and value > 0:
                self.prompt_tokens = int(value)

    def feed(self, chunk: bytes | str) -> None:
        if not chunk:
            return
        text = chunk.decode("utf-8", errors="ignore") if isinstance(chunk, (bytes, bytearray)) else str(chunk)
        window = self._carry + text
        parts = window.split("\n")
        self._carry = parts.pop()
        if len(self._carry) > self._MAX_CARRY:
            # A single line this long cannot be a usage chunk; keep only the
            # tail so memory stays bounded.
            self._carry = self._carry[-self._MAX_CARRY:]
        for line in parts:
            self._handle_line(line)

    def tokens(self) -> int | None:
        return self.prompt_tokens


@dataclass
class CacheEntry:
    filename: str
    model: str
    prefix_hash: str
    size_bytes: int
    created_at: float
    last_used_at: float

    def to_json(self) -> dict[str, Any]:
        return {
            "filename": self.filename,
            "model": self.model,
            "prefix_hash": self.prefix_hash,
            "size_bytes": int(self.size_bytes),
            "created_at": float(self.created_at),
            "last_used_at": float(self.last_used_at),
        }

    @classmethod
    def from_json(cls, raw: Any) -> CacheEntry | None:
        if not isinstance(raw, dict):
            return None
        filename = raw.get("filename")
        if not isinstance(filename, str) or not _valid_cache_filename(filename):
            return None
        try:
            return cls(
                filename=filename,
                model=str(raw.get("model", "")),
                prefix_hash=str(raw.get("prefix_hash", "")),
                size_bytes=int(raw.get("size_bytes", 0) or 0),
                created_at=float(raw.get("created_at", 0.0) or 0.0),
                last_used_at=float(raw.get("last_used_at", 0.0) or 0.0),
            )
        except (TypeError, ValueError):
            return None


def _valid_cache_filename(name: str) -> bool:
    """Only plain `gw-*.bin` basenames may reach the backend or a deletion."""
    return (isinstance(name, str) and name.startswith("gw-") and name.endswith(".bin")
            and "/" not in name and "\\" not in name and ".." not in name
            and len(name) <= 200)


@dataclass
class PendingSave:
    prefix: SlotPrefix
    prompt_tokens: int
    bytes_estimate: int


@dataclass
class SlotContext:
    """Per-request identity of the slot-cache work for one chat completion."""
    id: int
    prefix: SlotPrefix
    estimated_prompt_tokens: int = 0
    epoch: Any = None
    restored: bool = False

    @property
    def filename(self) -> str:
        return self.prefix.filename


@dataclass
class SlotResult:
    ok: bool
    status: int | None = None
    n_saved: int | None = None
    n_written: int | None = None
    n_restored: int | None = None
    error: str = ""
    elapsed_s: float = 0.0


def _as_int(value: Any) -> int | None:
    if isinstance(value, bool):
        return None
    if isinstance(value, (int, float)):
        return int(value)
    return None


class SlotCacheManager:
    """Save/restore the slot KV of large stable prefixes; never blocks a request."""

    def __init__(self, cfg: Any, *, http: Any | None = None,
                 now: Callable[[], float] = time.time,
                 mono: Callable[[], float] = time.monotonic) -> None:
        self.cfg = cfg
        self._now = now
        self._mono = mono
        wanted = bool(getattr(cfg, "slot_cache_enabled", False))
        path = str(getattr(cfg, "slot_cache_path", "") or "").strip()
        self.enabled = wanted and bool(path)
        if wanted and not path:
            LOG.warning("[slot_cache] enabled = true but slot_save_path is empty: "
                        "auto slot-cache stays disabled")
        self._http = http
        self._owns_http = http is None
        if self._http is None:
            self._http = httpx.AsyncClient(
                timeout=httpx.Timeout(connect=2.0, read=None, write=10.0, pool=2.0),
                limits=httpx.Limits(max_connections=4, max_keepalive_connections=2,
                                    keepalive_expiry=10.0),
                trust_env=False,
            )
        self._ids = 0
        self._entries: dict[str, CacheEntry] = {}
        self._pending: dict[str, PendingSave] = {}
        self._timers: dict[str, asyncio.Task] = {}
        self._inflight: dict[str, set[int]] = {}
        self._restoring: set[str] = set()
        self._warm_model: str | None = None
        self._warm_epoch: Any = None
        self._warm_at: float = 0.0
        self.stats: dict[str, int] = {
            "candidates": 0,
            "saves": 0,
            "save_failures": 0,
            "skipped_small": 0,
            "skipped_cached": 0,
            "restore_checks": 0,
            "restores": 0,
            "restore_misses": 0,
            "restore_failures": 0,
            "warmup_failures": 0,
            "evictions": 0,
        }
        self.last_save: dict[str, Any] | None = None
        self.last_restore: dict[str, Any] | None = None
        self._load_state()
        if self.enabled:
            self._sync_local()

    # -- configuration helpers --------------------------------------------- #
    @property
    def slot(self) -> int:
        return max(0, int(getattr(self.cfg, "slot_cache_slot", 0) or 0))

    def _url_for(self, model: str) -> str:
        template = str(getattr(self.cfg, "slot_cache_url_template", "") or DEFAULT_URL_TEMPLATE)
        base = str(getattr(self.cfg, "backend_url", "") or "").rstrip("/")
        return template.format(backend_url=base, model=quote(model, safe=""), slot=self.slot)

    def _state_path(self) -> Path | None:
        raw = str(getattr(self.cfg, "slot_cache_state_file", "") or "").strip()
        if not raw:
            models_cache = str(getattr(self.cfg, "models_cache", "") or "").strip()
            if not models_cache:
                return None
            raw = str(Path(models_cache).parent / "slot-cache-index.json")
        return Path(raw)

    # -- persistent index --------------------------------------------------- #
    def _load_state(self) -> None:
        path = self._state_path()
        if path is None or not self.enabled:
            return
        try:
            if not path.is_file():
                return
            raw = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError) as exc:
            LOG.warning("slot cache index %s unreadable, starting empty: %s", path, exc)
            return
        entries = raw.get("entries") if isinstance(raw, dict) else None
        if isinstance(entries, dict):
            for item in entries.values():
                entry = CacheEntry.from_json(item)
                if entry is not None:
                    self._entries[entry.filename] = entry

    def _persist(self) -> None:
        path = self._state_path()
        if path is None or not self.enabled:
            return
        payload = {
            "version": STATE_VERSION,
            "entries": {name: e.to_json() for name, e in self._entries.items()},
        }
        try:
            path.parent.mkdir(parents=True, exist_ok=True)
            tmp = path.with_name(path.name + ".tmp")
            tmp.write_text(json.dumps(payload, indent=1, sort_keys=True), encoding="utf-8")
            os.replace(tmp, path)
        except OSError as exc:
            LOG.debug("slot cache index %s not written: %s", path, exc)

    # -- local cache directory (when visible from the gateway) -------------- #
    def _local_dir(self) -> Path | None:
        raw = str(getattr(self.cfg, "slot_cache_path", "") or "").strip()
        if not raw:
            return None
        try:
            path = Path(raw)
            return path if path.is_dir() else None
        except OSError:
            return None

    def mode(self) -> str:
        if not self.enabled:
            return "disabled"
        return "local" if self._local_dir() is not None else "remote"

    def _sync_local(self) -> None:
        local = self._local_dir()
        if local is None:
            return
        try:
            on_disk: dict[str, os.stat_result] = {}
            for item in local.iterdir():
                if item.is_file() and _valid_cache_filename(item.name):
                    try:
                        on_disk[item.name] = item.stat()
                    except OSError:
                        continue
        except OSError:
            return
        changed = False
        for name in list(self._entries):
            if name not in on_disk:
                del self._entries[name]
                changed = True
        for name, st in on_disk.items():
            entry = self._entries.get(name)
            if entry is None:
                model, _, prefix_hash = name[3:-4].rpartition("-")
                self._entries[name] = CacheEntry(
                    filename=name, model=model, prefix_hash=prefix_hash,
                    size_bytes=int(st.st_size), created_at=float(st.st_mtime),
                    last_used_at=float(st.st_mtime),
                )
                changed = True
            elif entry.size_bytes != int(st.st_size):
                entry.size_bytes = int(st.st_size)
                changed = True
        if changed:
            self._persist()

    # -- request lifecycle --------------------------------------------------- #
    def prepare(self, model: str | None, path: str, payload: Any) -> SlotContext | None:
        """Cheap, side-effect free: decide whether this request takes part."""
        if not self.enabled or not isinstance(model, str) or not model:
            return None
        if not isinstance(payload, dict):
            return None
        norm = (path or "").lstrip("/").lower()
        if norm != "v1/chat/completions":
            return None
        prefix = extract_prefix(model, payload)
        if prefix is None:
            return None
        self._ids += 1
        return SlotContext(id=self._ids, prefix=prefix,
                           estimated_prompt_tokens=prefix.estimated_prompt_tokens)

    def _is_cold(self, model: str, epoch: Any, busy: bool = False) -> tuple[bool, str]:
        if self._warm_model != model:
            return True, "model_change" if self._warm_model else "cold_start"
        if epoch is not None and epoch != self._warm_epoch:
            return True, "backend_epoch"
        idle_limit = float(getattr(self.cfg, "slot_cache_cold_after_idle_s", 0.0) or 0.0)
        # A long stream keeps the slot busy: its age since the last completion
        # says nothing about llama-swap unloading it, so the idle heuristic is
        # ignored while at least one request for this model is already in
        # flight (before counting the request being admitted).
        if not busy and idle_limit > 0 and self._warm_at > 0 and (self._mono() - self._warm_at) > idle_limit:
            return True, "idle_unload"
        return False, ""

    async def ensure_ready(self, model: str | None, ctx: SlotContext | None,
                           epoch: Any = None) -> None:
        """Before relaying a chat completion: flush an imminent-swap save, restore if cold.

        Never raises (except cancellation, after cleaning up). Bounded by the
        configured load/restore/flush timeouts.
        """
        if not self.enabled or ctx is None or not model:
            return
        ctx.epoch = epoch
        busy = self.in_flight(model) > 0
        self._inflight.setdefault(model, set()).add(ctx.id)
        try:
            cold, reason = self._is_cold(model, epoch, busy=busy)
            if not cold:
                # Activity on the warm model: the model is demonstrably still in
                # use, so the idle-unload clock restarts now, and the save
                # debounce restarts from the end of this new turn.
                self._warm_at = self._mono()
                self._cancel_timer(model)
                return
            # A save pending for the model about to be swapped out must run while
            # that model is still the loaded one; bound it so the user waits little.
            await self.flush_pending(exclude=model,
                                     timeout=float(getattr(self.cfg, "slot_cache_flush_timeout_s", 10.0) or 10.0))
            filename = ctx.prefix.filename
            if model in self._restoring:
                return
            if not self._has_file(filename):
                self.stats["restore_misses"] += 1
                return
            self._restoring.add(model)
            try:
                self.stats["restore_checks"] += 1
                load_timeout = float(getattr(self.cfg, "slot_cache_load_timeout_s", 0.0) or 0.0)
                # The target model may not be loaded yet (swap). A GET on its
                # slots list goes through llama-swap's normal dispatch, which
                # loads it; the streaming relay keeps the SSE socket warm.
                if load_timeout > 0 and not await self._warmup(model, load_timeout):
                    self.stats["warmup_failures"] += 1
                    LOG.info("slot cache warmup failed (fail-open) model=%s reason=%s",
                             model, reason)
                    return
                restore_timeout = float(getattr(self.cfg, "slot_cache_restore_timeout_s", 8.0) or 8.0)
                res = await self._post_slot(model, "restore", filename, restore_timeout)
                if res.ok:
                    self._touch(filename)
                    self.stats["restores"] += 1
                    self._warm_model = model
                    self._warm_epoch = epoch
                    self._warm_at = self._mono()
                    ctx.restored = True
                    self.last_restore = {
                        "model": model,
                        "filename": filename,
                        "n_restored": res.n_restored,
                        "at": self._now(),
                        "reason": reason,
                    }
                    LOG.info("slot cache restored model=%s file=%s n_restored=%s "
                             "reason=%s took=%.2fs", model, filename,
                             res.n_restored, reason, res.elapsed_s)
                else:
                    self.stats["restore_failures"] += 1
                    if res.status in {400, 404, 409, 410, 422} or res.status == 200:
                        self._drop_entry(filename)
                    LOG.info("slot cache restore failed (fail-open) model=%s file=%s "
                             "reason=%s status=%s error=%s",
                             model, filename, reason, res.status, res.error)
            finally:
                self._restoring.discard(model)
        except Exception as exc:  # noqa: BLE001 - fail-open by contract
            LOG.info("slot cache ensure_ready failed (fail-open) model=%s: %s", model, exc)
        except BaseException:
            self._inflight.get(model, set()).discard(ctx.id)
            raise

    def after_response(self, model: str | None, ctx: SlotContext | None,
                       prompt_tokens: int | None = None, ok: bool = True) -> None:
        """After a served chat completion: schedule a background save if eligible."""
        if ctx is None:
            return
        try:
            if not self.enabled or not model:
                return
            self._inflight.get(model, set()).discard(ctx.id)
            if not ok:
                # A failed turn must not leave an older successful turn's
                # candidate without its debounce timer.
                self._resume_pending_timer(model)
                return
            tokens = prompt_tokens if (isinstance(prompt_tokens, int) and prompt_tokens > 0) \
                else ctx.estimated_prompt_tokens
            if tokens < int(getattr(self.cfg, "slot_cache_min_prompt_tokens", 2000)):
                self.stats["skipped_small"] += 1
                self._resume_pending_timer(model)
                return
            prefix = ctx.prefix
            self._warm_model = model
            self._warm_epoch = ctx.epoch
            self._warm_at = self._mono()
            if self._has_file(prefix.filename):
                self.stats["skipped_cached"] += 1
                self._resume_pending_timer(model)
                return
            bytes_per_token = max(1, int(getattr(self.cfg, "slot_cache_estimated_bytes_per_token", 65536)))
            bytes_estimate = int(max(1, tokens) * bytes_per_token)
            pending = self._pending.get(model)
            if pending is not None and pending.prefix.filename == prefix.filename:
                pending.prompt_tokens = tokens
                pending.bytes_estimate = bytes_estimate
                self._schedule_timer(model)
                return
            self.stats["candidates"] += 1
            self._pending[model] = PendingSave(prefix=prefix, prompt_tokens=tokens,
                                               bytes_estimate=bytes_estimate)
            self._schedule_timer(model)
        except Exception as exc:  # noqa: BLE001 - fail-open by contract
            LOG.debug("slot cache after_response failed (fail-open): %s", exc)

    def abort(self, model: str | None, ctx: SlotContext | None) -> None:
        """A request ended without a successful response: stop tracking it."""
        if ctx is None or not model:
            return
        try:
            self._inflight.get(model, set()).discard(ctx.id)
            # An aborted warm turn cancels the debounce timer in ensure_ready():
            # if an older candidate is pending for this still-warm model, it must
            # get its timer back now that nothing is in flight.
            self._resume_pending_timer(model)
        except Exception as exc:  # noqa: BLE001 - fail-open by contract
            LOG.debug("slot cache abort ignored: %s", exc)

    def _resume_pending_timer(self, model: str) -> None:
        """Restart the debounce for a pending candidate once the model is idle."""
        if model not in self._pending:
            return
        if self._warm_model != model:
            return
        if self.in_flight(model) > 0:
            return
        self._schedule_timer(model)

    def in_flight(self, model: str) -> int:
        return len(self._inflight.get(model, ()))

    # -- debounce & flush ---------------------------------------------------- #
    def _schedule_timer(self, model: str) -> None:
        self._cancel_timer(model)
        delay = max(0.0, float(getattr(self.cfg, "slot_cache_idle_delay_s", 15.0)))
        try:
            self._timers[model] = asyncio.create_task(self._debounce(model, delay))
        except RuntimeError:
            # No running loop (sync caller): the pending candidate stays for the
            # next flush_pending()/close().
            self._timers.pop(model, None)

    def _cancel_timer(self, model: str) -> None:
        task = self._timers.pop(model, None)
        if task is not None and not task.done():
            task.cancel()

    async def _debounce(self, model: str, delay: float) -> None:
        try:
            if delay > 0:
                await asyncio.sleep(delay)
            pending = self._pending.get(model)
            if pending is None:
                return
            if self._warm_model != model:
                return
            if self.in_flight(model) > 0:
                # A turn is still being served: its completion reschedules us.
                return
            self._pending.pop(model, None)
            await self._save_candidate(model, pending)
        except asyncio.CancelledError:
            pass
        except Exception as exc:  # noqa: BLE001
            LOG.info("slot cache debounce save failed (fail-open): %s", exc)
        finally:
            if self._timers.get(model) is asyncio.current_task():
                self._timers.pop(model, None)

    async def flush_pending(self, exclude: str | None = None,
                            timeout: float | None = None) -> None:
        """Save pending candidates now (idle timer, model swap, shutdown)."""
        if not self.enabled:
            return
        models = [m for m in list(self._pending) if m != exclude]
        if not models:
            return
        loop = asyncio.get_running_loop()
        deadline = None if timeout is None else loop.time() + max(0.0, timeout)
        for model in models:
            pending = self._pending.pop(model, None)
            if pending is None:
                continue
            self._cancel_timer(model)
            remain = None if deadline is None else max(0.05, deadline - loop.time())
            try:
                await asyncio.wait_for(self._save_candidate(model, pending), timeout=remain)
            except asyncio.TimeoutError:
                self.stats["save_failures"] += 1
                LOG.info("slot cache flush timed out for model=%s (fail-open)", model)
            except Exception as exc:  # noqa: BLE001
                self.stats["save_failures"] += 1
                LOG.info("slot cache flush failed for model=%s (fail-open): %s", model, exc)

    async def _save_candidate(self, model: str, pending: PendingSave) -> None:
        if not self.enabled:
            return
        filename = pending.prefix.filename
        if not _valid_cache_filename(filename):
            return
        t0 = self._mono()
        save_timeout = float(getattr(self.cfg, "slot_cache_save_timeout_s", 60.0) or 60.0)
        res = await self._post_slot(model, "save", filename, save_timeout)
        if not res.ok:
            self.stats["save_failures"] += 1
            LOG.info("slot cache save failed (fail-open) model=%s file=%s status=%s error=%s",
                     model, filename, res.status, res.error)
            return
        size = res.n_written if (res.n_written is not None and res.n_written > 0) \
            else pending.bytes_estimate
        now = self._now()
        self._sync_local()
        entry = self._entries.get(filename)
        if entry is None:
            self._entries[filename] = CacheEntry(
                filename=filename, model=model,
                prefix_hash=pending.prefix.prefix_hash, size_bytes=int(size),
                created_at=now, last_used_at=now,
            )
        else:
            entry.size_bytes = int(size)
            entry.last_used_at = now
            entry.model = model
        self.stats["saves"] += 1
        self.last_save = {
            "model": model,
            "filename": filename,
            "prompt_tokens": pending.prompt_tokens,
            "n_saved": res.n_saved,
            "bytes": int(size),
            "took_s": round(self._mono() - t0, 3),
            "at": now,
        }
        await self._enforce_quota(keep=filename)
        self._persist()
        LOG.info("slot cache saved model=%s file=%s tokens=%d bytes=%d took=%.2fs",
                 model, filename, pending.prompt_tokens, int(size), self._mono() - t0)

    # -- quotas & eviction --------------------------------------------------- #
    def _quota_exceeded(self) -> bool:
        max_files = max(0, int(getattr(self.cfg, "slot_cache_max_files", 4)))
        max_bytes = max(0, int(getattr(self.cfg, "slot_cache_max_bytes", 1_500_000_000)))
        return (
            (max_files <= 0 and bool(self._entries))
            or (max_files > 0 and len(self._entries) > max_files)
            or (max_bytes > 0 and sum(e.size_bytes for e in self._entries.values()) > max_bytes)
        )

    async def _enforce_quota(self, keep: str | None = None) -> list[str]:
        """Evict least-recently-used entries until count and size fit."""
        self._sync_local()
        max_files = max(0, int(getattr(self.cfg, "slot_cache_max_files", 4)))
        victims: list[str] = []
        while self._quota_exceeded():
            candidates = sorted(
                (e for name, e in self._entries.items() if name != keep),
                key=lambda e: (e.last_used_at, e.created_at, e.filename),
            )
            if not candidates:
                # The kept entry alone breaks the quota: a single file above
                # max_bytes (or max_files = 0) is not worth keeping.
                if keep is not None and keep in self._entries:
                    victims.append(keep)
                    del self._entries[keep]
                else:
                    # Nothing eligible: avoid spinning forever.
                    break
                break
            victim = candidates[0]
            victims.append(victim.filename)
            del self._entries[victim.filename]
        for name in victims:
            await self._delete_physical(name)
            self.stats["evictions"] += 1
            LOG.info("slot cache evicted file=%s (LRU, max_files=%d max_bytes=%d)",
                     name, max_files, int(getattr(self.cfg, "slot_cache_max_bytes", 0)))
        return victims

    async def _delete_physical(self, name: str) -> None:
        if not _valid_cache_filename(name):
            return
        local = self._local_dir()
        if local is not None:
            try:
                (local / name).unlink(missing_ok=True)
            except OSError as exc:
                LOG.info("slot cache could not unlink %s: %s", name, exc)
            return
        command = list(getattr(self.cfg, "slot_cache_evict_command", []) or [])
        if not command:
            LOG.info("slot cache evicted %s from the index; physical file left to "
                     "the card's tmpfiles TTL (cache dir not mounted, no evict_command)",
                     name)
            return
        cache_dir = str(getattr(self.cfg, "slot_cache_path", "") or "")
        full_path = str(Path(cache_dir) / name)
        try:
            argv = [str(arg).format(path=full_path, filename=name, cache_dir=cache_dir)
                    for arg in command]
        except (KeyError, IndexError, ValueError) as exc:
            LOG.info("slot cache evict_command template invalid: %s", exc)
            return
        try:
            proc = await asyncio.create_subprocess_exec(
                *argv, stdout=asyncio.subprocess.DEVNULL,
                stderr=asyncio.subprocess.DEVNULL,
            )
            try:
                await asyncio.wait_for(proc.wait(), timeout=10.0)
            except asyncio.TimeoutError:
                proc.kill()
                LOG.info("slot cache evict_command timed out for %s", name)
                return
            if proc.returncode != 0:
                LOG.info("slot cache evict_command exited %s for %s", proc.returncode, name)
        except Exception as exc:  # noqa: BLE001 - eviction never breaks serving
            LOG.info("slot cache evict_command failed for %s: %s", name, exc)

    # -- backend HTTP --------------------------------------------------------- #
    async def _warmup(self, model: str, timeout: float) -> bool:
        url = self._url_for(model)
        try:
            resp = await asyncio.wait_for(
                self._http.get(url, timeout=httpx.Timeout(
                    timeout, connect=min(3.0, timeout), pool=min(2.0, timeout))),
                timeout=timeout + 0.5,
            )
        except asyncio.TimeoutError:
            return False
        except Exception as exc:  # noqa: BLE001
            LOG.debug("slot cache warmup transport error model=%s: %s", model, exc)
            return False
        return getattr(resp, "status_code", 0) == 200

    async def _post_slot(self, model: str, action: str, filename: str,
                         timeout: float) -> SlotResult:
        t0 = self._mono()
        url = self._url_for(model)
        if not _valid_cache_filename(filename):
            return SlotResult(ok=False, error="invalid cache filename")
        try:
            resp = await asyncio.wait_for(
                self._http.post(
                    url, params={"action": action}, json={"filename": filename},
                    timeout=httpx.Timeout(timeout, connect=min(2.0, timeout),
                                          pool=min(2.0, timeout)),
                ),
                timeout=timeout + 0.5,
            )
        except asyncio.TimeoutError:
            return SlotResult(ok=False, error=f"timeout after {timeout:g}s")
        except Exception as exc:  # noqa: BLE001 - fail-open by contract
            return SlotResult(ok=False, error=f"{exc.__class__.__name__}: {exc}")
        status = int(getattr(resp, "status_code", 0) or 0)
        data: Any = {}
        try:
            if getattr(resp, "content", b""):
                data = resp.json()
        except Exception:  # noqa: BLE001
            data = {}
        if not isinstance(data, dict):
            data = {}
        n_saved = _as_int(data.get("n_saved"))
        n_written = _as_int(data.get("n_written"))
        n_restored = _as_int(data.get("n_restored"))
        ok = status == 200 and not data.get("error")
        # A 200 without the action's counter is not a success: an empty body
        # must never index a phantom file or mark a model warm.
        if action == "save" and (n_saved is None or n_saved <= 0):
            ok = False
        if action == "restore" and (n_restored is None or n_restored <= 0):
            ok = False
        error = str(data.get("error") or data.get("message") or "")
        if not ok and not error:
            if action == "save":
                error = f"save reply has no positive n_saved (status {status})"
            elif action == "restore":
                error = f"restore reply has no positive n_restored (status {status})"
            elif status != 200:
                error = f"unexpected status {status}"
        return SlotResult(ok=ok, status=status, n_saved=n_saved, n_written=n_written,
                          n_restored=n_restored, error="" if ok else error,
                          elapsed_s=round(self._mono() - t0, 3))

    # -- inventory helpers ---------------------------------------------------- #
    def _has_file(self, filename: str) -> bool:
        if self._local_dir() is not None:
            self._sync_local()
        return filename in self._entries

    def _touch(self, filename: str) -> None:
        entry = self._entries.get(filename)
        if entry is not None:
            entry.last_used_at = self._now()
            self._persist()

    def _drop_entry(self, filename: str) -> None:
        if self._entries.pop(filename, None) is not None:
            self._persist()

    def snapshot(self) -> dict[str, Any]:
        """Small JSON-safe view for /admin/status."""
        out: dict[str, Any] = {
            "enabled": self.enabled,
            "mode": self.mode(),
            "slot_save_path": str(getattr(self.cfg, "slot_cache_path", "") or ""),
            "min_prompt_tokens": int(getattr(self.cfg, "slot_cache_min_prompt_tokens", 2000)),
            "idle_delay_s": float(getattr(self.cfg, "slot_cache_idle_delay_s", 15.0)),
            "max_files": int(getattr(self.cfg, "slot_cache_max_files", 4)),
            "max_bytes": int(getattr(self.cfg, "slot_cache_max_bytes", 1_500_000_000)),
            "warm_model": self._warm_model,
            "restoring": sorted(self._restoring),
            "pending": sorted(self._pending),
            "entries": sorted(
                (e.to_json() for e in self._entries.values()),
                key=lambda e: e["last_used_at"], reverse=True,
            ),
            "total_bytes": sum(e.size_bytes for e in self._entries.values()),
            "stats": dict(self.stats),
            "last_save": self.last_save,
            "last_restore": self.last_restore,
        }
        return out

    async def close(self) -> None:
        """Flush a pending save (bounded), drop timers, close the HTTP client."""
        try:
            await self.flush_pending(timeout=min(5.0, float(
                getattr(self.cfg, "slot_cache_flush_timeout_s", 10.0) or 5.0)))
        except Exception as exc:  # noqa: BLE001 - close never raises
            LOG.debug("slot cache close flush ignored: %s", exc)
        for task in list(self._timers.values()):
            if not task.done():
                task.cancel()
        self._timers.clear()
        if self._http is not None:
            aclose = getattr(self._http, "aclose", None)
            if aclose is not None:
                try:
                    await aclose()
                except Exception as exc:  # noqa: BLE001 - close never raises
                    LOG.debug("slot cache http close ignored: %s", exc)
