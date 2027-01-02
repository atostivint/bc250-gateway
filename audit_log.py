"""Persistent JSONL audit journal for admin / power events (ticket #456).

Every maintenance window, wake attempt and smart-plug cut/restore that the
gateway performs is appended as one JSON object per line to
``maintenance-audit.jsonl``.  The journal exists so an operator can tell,
after the fact, where a hardware reset ended and a plug cut began
(#359 section 3.1/8): who asked, why, with which TTL, and whether it worked.

Guarantees, in order of importance:

* **No secret ever reaches the file.**  Records are built from an explicit
  field allow-list; the actor is a display name (``client.name``), never a
  key, and every string field is scrubbed of the configured credentials
  (exact-value scrub) plus ``Bearer ...`` / ``key=...`` style patterns.  The
  ``Authorization`` header is never read here.
* **Fail-open.**  A journal failure (unwritable directory, disk full, ...)
  is logged at WARNING without the record content and otherwise ignored:
  auditing must never fail a wake, a maintenance toggle or an inference
  request.  Records are small and these events are rare, so the append
  (with ``fsync``) stays off the hot path.
* **Bounded.**  Rotation by size *and* by line count, keeping
  ``backups`` archives (default 2: ``maintenance-audit.jsonl.1`` is the
  newest archive).  Writes and reads share one lock, and each record is
  emitted as a single ``write()`` of one line.
* **Tolerant reads.**  ``GET /admin/events`` on a missing or partially
  corrupt file returns the valid records it can parse instead of a 500.

Record schema (one JSON object per line, keys in this order)::

    {"utc": "2027-01-02T00:13:00.123456Z", "event": "maintenance_on",
     "actor": "interactive", "reason": "firmware upgrade",
     "ttl_seconds": 7200, "result": "ok"}

``model`` and ``detail`` keys appear only when relevant (wake/plug
records).  Events emitted today: ``maintenance_on``, ``maintenance_off``,
``maintenance_expired``, ``wake``, ``plug_on``, ``plug_off``.
"""

from __future__ import annotations

import json
import logging
import math
import os
import re
import threading
from contextlib import contextmanager
from contextvars import ContextVar
from datetime import datetime, timezone
from pathlib import Path
from collections.abc import Iterator
from typing import Any

LOG = logging.getLogger("bc250-gateway")

DEFAULT_FILENAME = "maintenance-audit.jsonl"
ENV_PATH_VAR = "BC250_GATEWAY_AUDIT_LOG"

DEFAULT_EVENTS_LIMIT = 100
MAX_EVENTS_LIMIT = 1000
DEFAULT_MAX_BYTES = 1_000_000
DEFAULT_MAX_LINES = 10_000
DEFAULT_BACKUPS = 2

_MAX_REASON_LEN = 500
_MAX_ACTOR_LEN = 64
_MAX_RESULT_LEN = 64
_MAX_MODEL_LEN = 200
_MAX_DETAIL_LEN = 300

_REDACT_KV = re.compile(
    r"(?i)\b(bearer|token|secret|passwd|password|api[_-]?key|access[_-]?token)\b\s*[:=]?\s*\S+")
_REDACT_UUID = re.compile(
    r"\b[0-9a-fA-F]{8}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{12}\b")
_REDACT_HEX = re.compile(r"\b[0-9a-fA-F]{32,}\b")

_EVENT_RE = re.compile(r"[^a-z0-9_]+")

_actor_var: ContextVar[str] = ContextVar("bc250_audit_actor", default="system")


def current_actor() -> str:
    """Actor label for the current task ("system" unless an endpoint set one)."""
    return _actor_var.get() or "system"


@contextmanager
def audit_actor(actor: Any) -> Iterator[None]:
    """Attribute audit records emitted inside the block to actor (a name)."""
    token = _actor_var.set(actor_label(actor) if actor else "system")
    try:
        yield
    finally:
        _actor_var.reset(token)


def _clean_text(value: Any, max_len: int, secrets: tuple[str, ...] = ()) -> str:
    text = "" if value is None else str(value)
    text = "".join(ch if (ch.isprintable() or ch in " \t") else " " for ch in text)
    for secret in secrets:
        if secret:
            text = text.replace(secret, "***")
    text = _REDACT_KV.sub(lambda m: f"{m.group(1)} ***", text)
    text = _REDACT_UUID.sub("***", text)
    text = _REDACT_HEX.sub("***", text)
    return text.strip()[:max_len]


def _clean_event(value: Any) -> str:
    return _EVENT_RE.sub("_", str(value or "").lower()).strip("_")[:64] or "unknown"


def _clean_ttl(value: Any) -> int | float | None:
    if value is None or isinstance(value, bool):
        return None
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    if not math.isfinite(number):
        return None
    return int(number) if number.is_integer() else number


def _clean_actor(value: Any, secrets: tuple[str, ...] = ()) -> str:
    text = _clean_text(value, _MAX_ACTOR_LEN, secrets)
    return text or "unknown"


def actor_label(client: Any) -> str:
    """Display name for audit records: a client/record name, never a credential.

    Accepts a Client (or anything with a name attribute) or a plain string.
    The key is deliberately not even read.
    """
    name = getattr(client, "name", client)
    return _clean_actor(name)


def resolve_audit_path(cfg: Any) -> Path:
    """Where the journal lives, in precedence order:

    $BC250_GATEWAY_AUDIT_LOG -> [audit] path -> maintenance-audit.jsonl
    next to models_cache (the gateway state directory), falling back to
    next to keepawake_file.
    """
    env = os.environ.get(ENV_PATH_VAR, "").strip()
    if env:
        return Path(env)
    configured = str(getattr(cfg, "audit_log_path", "") or "").strip()
    if configured:
        return Path(configured)
    anchor = getattr(cfg, "models_cache", "") or getattr(cfg, "keepawake_file", "")
    if anchor:
        return Path(anchor).parent / DEFAULT_FILENAME
    return Path("/var/lib/bc250-gateway") / DEFAULT_FILENAME


def clamp_limit(value: Any) -> int:
    """Bound an events limit (default 100, hard max 1000, min 1)."""
    try:
        limit = int(value)
    except (TypeError, ValueError):
        limit = DEFAULT_EVENTS_LIMIT
    return max(1, min(MAX_EVENTS_LIMIT, limit))


def build_record(event: Any, *, actor: Any = None, reason: Any = "",
                 ttl_seconds: Any = None, result: Any = None,
                 model: Any = None, detail: Any = None,
                 secrets: tuple[str, ...] = (),
                 now: datetime | None = None) -> dict[str, Any]:
    """One sanitized audit record. actor=None means current_actor()."""
    stamp = (now or datetime.now(timezone.utc)).astimezone(timezone.utc)
    record: dict[str, Any] = {
        "utc": stamp.isoformat().replace("+00:00", "Z"),
        "event": _clean_event(event),
        "actor": _clean_actor(current_actor() if actor is None else actor, secrets),
        "reason": _clean_text(reason, _MAX_REASON_LEN, secrets),
        "ttl_seconds": _clean_ttl(ttl_seconds),
        "result": (_clean_text(result, _MAX_RESULT_LEN, secrets) or None),
    }
    cleaned_model = _clean_text(model, _MAX_MODEL_LEN, secrets)
    if cleaned_model:
        record["model"] = cleaned_model
    cleaned_detail = _clean_text(detail, _MAX_DETAIL_LEN, secrets)
    if cleaned_detail:
        record["detail"] = cleaned_detail
    return record


def _sanitize_loaded(raw: dict[str, Any],
                     secrets: tuple[str, ...]) -> dict[str, Any] | None:
    """Project a parsed line onto the record schema; None when unusable."""
    event = raw.get("event")
    utc = raw.get("utc")
    if not isinstance(event, str) or not event.strip():
        return None
    if not isinstance(utc, str) or not utc.strip():
        return None
    record: dict[str, Any] = {
        "utc": _clean_text(utc, 64, secrets),
        "event": _clean_event(event),
        "actor": _clean_actor(raw.get("actor"), secrets),
        "reason": _clean_text(raw.get("reason"), _MAX_REASON_LEN, secrets),
        "ttl_seconds": _clean_ttl(raw.get("ttl_seconds")),
        "result": (_clean_text(raw.get("result"), _MAX_RESULT_LEN, secrets) or None),
    }
    for key, max_len in (("model", _MAX_MODEL_LEN), ("detail", _MAX_DETAIL_LEN)):
        cleaned = _clean_text(raw.get(key), max_len, secrets)
        if cleaned:
            record[key] = cleaned
    return record


class AuditLog:
    """Append-only JSONL journal with size/line rotation. Never raises."""

    def __init__(self, path: str | Path, *, enabled: bool = True,
                 max_bytes: int = DEFAULT_MAX_BYTES,
                 max_lines: int = DEFAULT_MAX_LINES,
                 backups: int = DEFAULT_BACKUPS,
                 secrets: Any = ()) -> None:
        self.path = Path(path)
        self.enabled = bool(enabled)
        try:
            self.max_bytes = max(64, int(max_bytes))
        except (TypeError, ValueError):
            self.max_bytes = DEFAULT_MAX_BYTES
        try:
            self.max_lines = max(1, int(max_lines))
        except (TypeError, ValueError):
            self.max_lines = DEFAULT_MAX_LINES
        try:
            self.backups = max(0, min(5, int(backups)))
        except (TypeError, ValueError):
            self.backups = DEFAULT_BACKUPS
        # Every configured credential is scrubbed by exact value, however
        # short: filtering only empties (review #456 - a short key in a
        # free-text reason must never reach the file or /admin/events).
        self._secrets = tuple(str(s) for s in secrets if s)
        self._lock = threading.Lock()
        self._lines: int | None = None

    def record(self, event: Any, *, actor: Any = None, reason: Any = "",
               ttl_seconds: Any = None, result: Any = None,
               model: Any = None, detail: Any = None) -> dict[str, Any] | None:
        """Append one record; returns it, or None when disabled/failed."""
        if not self.enabled:
            return None
        entry = build_record(event, actor=actor, reason=reason,
                             ttl_seconds=ttl_seconds, result=result,
                             model=model, detail=detail, secrets=self._secrets)
        line = json.dumps(entry, ensure_ascii=False, separators=(",", ":"))
        with self._lock:
            try:
                self.path.parent.mkdir(parents=True, exist_ok=True)
                self._maybe_rotate(len(line.encode("utf-8")) + 1)
                with open(self.path, "a", encoding="utf-8") as flux:
                    flux.write(line + "\n")
                    flux.flush()
                    try:
                        os.fsync(flux.fileno())
                    except OSError:
                        pass
                self._lines = (self._lines or 0) + 1
            except Exception as exc:  # noqa: BLE001 - auditing never fails a caller
                LOG.warning("audit log write failed, event %s dropped: %s",
                            entry["event"], exc)
                return None
        return entry

    def _archive(self, index: int) -> Path:
        return Path(f"{self.path}.{index}")

    def _count_lines(self) -> int:
        try:
            with open(self.path, encoding="utf-8", errors="replace") as flux:
                return sum(1 for _ in flux)
        except OSError:
            return 0

    def _maybe_rotate(self, incoming_bytes: int) -> None:
        if self._lines is None:
            self._lines = self._count_lines()
        try:
            size = self.path.stat().st_size
        except OSError:
            self._lines = 0
            return
        if size > 0 and (size + incoming_bytes > self.max_bytes
                         or self._lines >= self.max_lines):
            self._rotate()
            self._lines = 0

    def _rotate(self) -> None:
        if self.backups <= 0:
            self.path.unlink(missing_ok=True)
            return
        for index in range(self.backups - 1, 0, -1):
            source = self._archive(index)
            if source.exists():
                source.replace(self._archive(index + 1))
        if self.path.exists():
            self.path.replace(self._archive(1))

    def read(self, limit: int = DEFAULT_EVENTS_LIMIT) -> list[dict[str, Any]]:
        """The most recent limit records, newest first.

        A missing journal reads as empty; corrupt lines are skipped;
        loaded records are re-scrubbed so a configured credential can never
        be echoed even if it somehow landed in the file.
        """
        limit = clamp_limit(limit)
        with self._lock:
            files = [self._archive(i) for i in range(self.backups, 0, -1)]
            files.append(self.path)
            records: list[dict[str, Any]] = []
            for path in files:
                try:
                    lines = path.read_text(
                        encoding="utf-8", errors="replace").splitlines()
                except OSError:
                    continue
                for line in lines:
                    if not line.strip():
                        continue
                    try:
                        parsed = json.loads(line)
                    except (ValueError, TypeError):
                        continue
                    if not isinstance(parsed, dict):
                        continue
                    cleaned = _sanitize_loaded(parsed, self._secrets)
                    if cleaned is not None:
                        records.append(cleaned)
            return records[-limit:][::-1]
