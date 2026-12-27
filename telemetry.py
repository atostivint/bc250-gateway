"""Lightweight in-process telemetry for bc250-gateway bottleneck hunting.

Everything here is a plain in-memory counter or histogram: no client library,
no background thread, no exporter, no per-request allocation beyond one dict
probe.  Two consumers read it:

  * ``render_lines()`` -> Prometheus text exposition, appended to /metrics;
  * ``summary()``      -> JSON digest, returned under /admin/status.

Wire-up is one line at the place that owns the number::

    from telemetry import observe_ttft, record_request
    observe_ttft(elapsed, model=model, priority=priority)
    record_request(model=model, priority=priority,
                   status_class=status_class(upstream_status))

Series names live here and nowhere else, so /metrics, /admin/status and call
sites cannot drift apart.  Nothing in this module touches the gateway, the
event loop or the network: it stays importable from any module (including
``metrics.py`` and ``admin.py``) without an import cycle.

Where a family does not exist yet on ``main`` (there is no ``batch_*`` series
class today), recording through ``incr()`` is enough: rendering is generic, so
``bc250_gateway_batch_*`` lines appear as soon as the batch worker records one
with ``record_batch_item()``.

Caller attribution is part of the same contract: ``RequestTrace`` resolves who is
calling (configured client name, else the ``X-BC250-Client`` header, else
``anonymous``), feeds the per-caller counter and the last-request gauge, emits
exactly one structured INFO line per request (the Loki consumer), and keeps a
bounded ring buffer of the latest requests for /admin/status.

One name is deliberately not ``requests_total``: ``metrics.py`` already exposes
``bc250_gateway_requests_total`` with a ``priority`` label only, and Prometheus
rejects a family whose series disagree on label names (and a duplicated TYPE
line breaks the scrape outright).  The per-model breakdown therefore lands in
``bc250_gateway_requests_by_model_total``; the priority-only counter is left
exactly as it was.
"""

from __future__ import annotations

import logging
import math
import re
import threading
import time
from collections import deque
from typing import Any

LOG = logging.getLogger("bc250-gateway")

PREFIX = "bc250_gateway"

# -- series names ---------------------------------------------------------- #
TTFT_SECONDS = "ttft_seconds"
UPSTREAM_DURATION_SECONDS = "upstream_duration_seconds"
QUEUE_WAIT_SECONDS = "queue_wait_seconds"
QUEUE_TIMEOUTS_TOTAL = "queue_timeouts_total"
WAKE_DURATION_SECONDS = "wake_duration_seconds"
MODEL_SWITCHES_TOTAL = "model_switches_total"
REQUESTS_TOTAL = "requests_by_model_total"
BACKEND_ERRORS_TOTAL = "backend_errors_total"
BATCH_REQUESTS_TOTAL = "batch_requests_total"
REQUESTS_BY_CLIENT_TOTAL = "requests_by_client_total"
LAST_REQUEST_TIMESTAMP_SECONDS = "last_request_timestamp_seconds"
AUTH_REJECTS_TOTAL = "auth_rejects_total"

# Latency buckets, seconds: from an in-process cache hit to a cold wake plus a
# full 300s generation.  Wide and cheap enough to keep the tail visible.
DEFAULT_BUCKETS: tuple[float, ...] = (
    0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1.0, 2.5, 5.0, 10.0, 30.0,
    60.0, 120.0, 300.0, 600.0,
)

HELP: dict[str, str] = {
    TTFT_SECONDS: "Time to first byte relayed from upstream, in seconds.",
    UPSTREAM_DURATION_SECONDS: "Total duration of one upstream exchange, in seconds.",
    QUEUE_WAIT_SECONDS: "Time a request spent waiting in the admission queue, in seconds.",
    QUEUE_TIMEOUTS_TOTAL: "Requests that gave up waiting for an admission slot.",
    WAKE_DURATION_SECONDS: "Duration of a backend wake until it answered healthy.",
    MODEL_SWITCHES_TOTAL: "Times the backend was asked for a different model.",
    REQUESTS_TOTAL: (
        "Requests admitted, by model, priority and status class. Complements "
        "bc250_gateway_requests_total, which keeps its priority-only labels."
    ),
    BACKEND_ERRORS_TOTAL: "Upstream or backend failures, by call site.",
    BATCH_REQUESTS_TOTAL: "Batch items executed, by model and outcome.",
    REQUESTS_BY_CLIENT_TOTAL: (
        "Requests admitted, by caller, model, priority and status class. The "
        "client label is bounded: past a fixed number of distinct callers every "
        "new name lands in the \"other\" bucket instead of creating a series."
    ),
    LAST_REQUEST_TIMESTAMP_SECONDS: (
        "Unix epoch of the last request seen from a caller/model pair, for "
        "Grafana topk(5, ...) panels."
    ),
    AUTH_REJECTS_TOTAL: (
        "Requests refused by gateway authentication before any caller is known."
    ),
}

HISTOGRAM_NAMES: frozenset[str] = frozenset({
    TTFT_SECONDS,
    UPSTREAM_DURATION_SECONDS,
    QUEUE_WAIT_SECONDS,
    WAKE_DURATION_SECONDS,
})

COUNTER_NAMES: frozenset[str] = frozenset({
    QUEUE_TIMEOUTS_TOTAL,
    MODEL_SWITCHES_TOTAL,
    REQUESTS_TOTAL,
    BACKEND_ERRORS_TOTAL,
    BATCH_REQUESTS_TOTAL,
    REQUESTS_BY_CLIENT_TOTAL,
    AUTH_REJECTS_TOTAL,
})

# -- caller attribution ---------------------------------------------------- #
# The name an unauthenticated request gets, and the fixed bucket every caller
# past the label cap collapses into: a caller that invents a fresh
# `X-BC250-Client` on every request must not be able to grow the series count.
ANONYMOUS_CALLER = "anonymous"
OTHER_CALLER = "other"
MAX_CLIENT_LABELS = 24
MAX_CLIENT_CHARS = 48
MAX_MODEL_CHARS = 64
MAX_PATH_CHARS = 120
# How many finished requests /admin/status keeps for the Home Assistant sensor.
RECENT_REQUESTS = 30

_CALLER_UNSAFE = re.compile(r"[^A-Za-z0-9._:@-]+")

_Labels = tuple[tuple[str, str], ...]


def _labels(**labels: Any) -> _Labels:
    """Normalise keyword labels into a sorted, hashable, render-ready tuple."""
    return tuple(sorted(
        (key, str(value))
        for key, value in labels.items()
        if value is not None
    ))


def _escape(value: str) -> str:
    """Escape a label value for the Prometheus text format."""
    return value.replace("\\", "\\\\").replace("\n", "\\n").replace('"', '\\"')


def _format_labels(labels: _Labels, extra: tuple[tuple[str, str], ...] = ()) -> str:
    pairs = [f'{key}="{_escape(value)}"' for key, value in (*extra, *labels)]
    return "{" + ",".join(pairs) + "}" if pairs else ""


def _header(base: str, name: str, kind: str) -> list[str]:
    """HELP/TYPE preamble for one metric family (once per name, never per series)."""
    lines = []
    help_text = HELP.get(name)
    if help_text:
        lines.append(f"# HELP {base} {help_text}")
    lines.append(f"# TYPE {base} {kind}")
    return lines


def status_class(code: Any) -> str:
    """Map an HTTP status to the ``status_class`` label value (``2xx``, ...)."""
    try:
        value = int(code)
    except (TypeError, ValueError):
        return "unknown"
    return f"{value // 100}xx" if 100 <= value <= 599 else "unknown"


def sanitize_caller(value: Any) -> str:
    """A caller name that is safe as a label and inside a log line.

    Anything outside a small charset is folded to ``-`` (so an injected
    ``"bob\\nlevel=ERROR"`` cannot break the log format or the exposition), and
    the result is truncated to :data:`MAX_CLIENT_CHARS`.
    """
    text = "" if value is None else str(value)
    text = _CALLER_UNSAFE.sub("-", text.strip()).strip("-.")
    return text[:MAX_CLIENT_CHARS].strip("-.")


def resolve_caller(client_name: Any = None, header: Any = None) -> str:
    """Which caller one request is attributed to.

    The auth config wins: a request that authenticates as a configured
    ``[[gateway.clients]]`` entry is that client, whatever header it also sends.
    Otherwise the ``X-BC250-Client`` header names the tool on the other end,
    sanitised and length-bounded by :func:`sanitize_caller`. With no usable name
    the request is ``anonymous`` -- the implicit client of an open gateway is
    anonymous, so such a request still lets its header speak.
    """
    known = sanitize_caller(client_name)
    if known and known.lower() != ANONYMOUS_CALLER:
        return known
    return sanitize_caller(header) or ANONYMOUS_CALLER


def _format_value(value: float) -> str:
    """Render one sample without ``%g`` truncation.

    Epoch gauges need their digits: ``f"{1767840000.5:g}"`` would round to
    ``1.76784e+09``, i.e. a timestamp minutes off.
    """
    if value == int(value) and abs(value) < 1e15:
        return str(int(value))
    return repr(float(value))


def _plain(value: Any, limit: int = MAX_MODEL_CHARS) -> str:
    """Single-line printable text: one request is one log line, always."""
    text = "" if value is None else str(value)
    text = "".join(
        ch if ch.isprintable() and not ch.isspace() else "_"
        for ch in text
    )
    return text[:limit] or "-"


def _model_label(model: Any) -> str:
    """Model label value: bounded, and ``unknown`` when the request named none."""
    text = "" if model is None else str(model).strip()
    return text[:MAX_MODEL_CHARS] or "unknown"


def _iso(epoch: Any) -> str | None:
    """Unix epoch as a UTC ISO-8601 second, or None while nothing happened yet."""
    if epoch is None:
        return None
    try:
        value = float(epoch)
    except (TypeError, ValueError):
        return None
    if not math.isfinite(value):
        return None
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(value))



class Histogram:
    """Fixed-bucket histogram: cumulative buckets, sum, count, min, max."""

    __slots__ = ("buckets", "count", "counts", "high", "low", "total")

    def __init__(self, buckets: tuple[float, ...] = DEFAULT_BUCKETS) -> None:
        self.buckets = tuple(sorted(float(b) for b in buckets)) or DEFAULT_BUCKETS
        # One extra bucket for the +Inf tail.
        self.counts = [0] * (len(self.buckets) + 1)
        self.total = 0.0
        self.count = 0
        self.low = math.inf
        self.high = -math.inf

    def observe(self, value: Any) -> None:
        """Record one observation. Non-finite values are ignored, negatives clamp."""
        try:
            seconds = float(value)
        except (TypeError, ValueError):
            return
        if not math.isfinite(seconds):
            return
        seconds = max(0.0, seconds)
        self.count += 1
        self.total += seconds
        self.low = min(self.low, seconds)
        self.high = max(self.high, seconds)
        for index, bound in enumerate(self.buckets):
            if seconds <= bound:
                self.counts[index] += 1
                return
        self.counts[-1] += 1

    def quantile(self, q: float) -> float:
        """Bucket-approximated quantile: the upper bound of the matching bucket.

        Prometheus histograms are not exact; this is the same approximation
        ``histogram_quantile`` makes, without needing a query engine.
        """
        if self.count == 0:
            return 0.0
        if not 0.0 < q <= 1.0:
            raise ValueError("quantile must be in (0, 1]")
        rank = q * self.count
        seen = 0
        for bound, hits in zip(self.buckets, self.counts, strict=False):
            seen += hits
            if seen >= rank:
                return bound
        return self.high

    def render(self, base: str, labels: _Labels) -> list[str]:
        """Samples of one series, without the HELP/TYPE header lines."""
        lines = []
        seen = 0
        for bound, hits in zip(self.buckets, self.counts, strict=False):
            seen += hits
            bucket_labels = _format_labels(labels, (("le", f"{bound:g}"),))
            lines.append(f"{base}_bucket{bucket_labels} {seen}")
        lines.append(f'{base}_bucket{_format_labels(labels, (("le", "+Inf"),))} {self.count}')
        lines.append(f"{base}_sum{_format_labels(labels)} {self.total:.6f}")
        lines.append(f"{base}_count{_format_labels(labels)} {self.count}")
        return lines

    def digest(self) -> dict[str, Any]:
        if self.count == 0:
            return {"count": 0}
        return {
            "count": self.count,
            "sum_s": round(self.total, 6),
            "avg_s": round(self.total / self.count, 6),
            "min_s": round(self.low, 6),
            "max_s": round(self.high, 6),
            "p50_s": round(self.quantile(0.50), 6),
            "p95_s": round(self.quantile(0.95), 6),
            "p99_s": round(self.quantile(0.99), 6),
        }


class Registry:
    """The counters and histograms of one process, behind one lock."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._counters: dict[str, dict[_Labels, float]] = {}
        self._gauges: dict[str, dict[_Labels, float]] = {}
        self._histograms: dict[str, dict[_Labels, Histogram]] = {}
        self._buckets: dict[str, tuple[float, ...]] = {}
        # Caller names already given a client label, capped by MAX_CLIENT_LABELS.
        self._clients: set[str] = set()

    # -- writing ----------------------------------------------------------- #
    def incr(self, name: str, amount: float = 1.0, **labels: Any) -> float:
        """Add ``amount`` to a counter series and return the new total."""
        try:
            delta = float(amount)
        except (TypeError, ValueError):
            return self.counter(name, **labels)
        if not math.isfinite(delta):
            return self.counter(name, **labels)
        key = _labels(**labels)
        with self._lock:
            series = self._counters.setdefault(name, {})
            series[key] = series.get(key, 0.0) + delta
            return series[key]

    def observe(self, name: str, seconds: Any, **labels: Any) -> None:
        """Record one observation into a histogram series."""
        key = _labels(**labels)
        with self._lock:
            series = self._histograms.setdefault(name, {})
            hist = series.get(key)
            if hist is None:
                hist = Histogram(self._buckets.get(name, DEFAULT_BUCKETS))
                series[key] = hist
            hist.observe(seconds)

    def set_buckets(self, name: str, buckets: tuple[float, ...]) -> None:
        """Choose non-default buckets for a histogram created afterwards."""
        self._buckets[str(name)] = tuple(float(b) for b in buckets)

    def set_gauge(self, name: str, value: Any, **labels: Any) -> float | None:
        """Set the current value of a gauge series; returns it."""
        try:
            number = float(value)
        except (TypeError, ValueError):
            return None
        if not math.isfinite(number):
            return None
        key = _labels(**labels)
        with self._lock:
            self._gauges.setdefault(name, {})[key] = number
        return number

    def client_label(self, caller: Any) -> str:
        """Bounded ``client`` label value for one caller name.

        Cardinality is the point of the cap: the first :data:`MAX_CLIENT_LABELS`
        distinct callers keep their own name, every later one shares the fixed
        :data:`OTHER_CALLER` bucket, so a caller inventing names cannot grow the
        series count. The mapping is stable for the life of the process (and is
        dropped by :meth:`reset`).
        """
        name = sanitize_caller(caller) or ANONYMOUS_CALLER
        with self._lock:
            if name in self._clients:
                return name
            if len(self._clients) >= MAX_CLIENT_LABELS:
                return OTHER_CALLER
            self._clients.add(name)
            return name

    # -- reading ----------------------------------------------------------- #
    def counter(self, name: str, **labels: Any) -> float:
        want = _labels(**labels)
        with self._lock:
            return self._counters.get(name, {}).get(want, 0.0)

    def histogram_count(self, name: str, **labels: Any) -> int:
        want = _labels(**labels)
        with self._lock:
            hist = self._histograms.get(name, {}).get(want)
            return hist.count if hist else 0

    def gauge(self, name: str, **labels: Any) -> float | None:
        want = _labels(**labels)
        with self._lock:
            return self._gauges.get(name, {}).get(want)

    def names(self) -> list[str]:
        with self._lock:
            return sorted({*self._counters, *self._gauges, *self._histograms})

    def render_lines(self) -> list[str]:
        """Prometheus exposition lines for every series held right now."""
        with self._lock:
            counters = {name: dict(series) for name, series in self._counters.items()}
            gauges = {name: dict(series) for name, series in self._gauges.items()}
            histograms = {
                name: dict(series) for name, series in self._histograms.items()
            }
        lines: list[str] = []
        for name in sorted(counters):
            base = f"{PREFIX}_{name}"
            lines.extend(_header(base, name, "counter"))
            series = counters[name]
            for key in sorted(series):
                lines.append(f"{base}{_format_labels(key)} {series[key]:g}")
        for name in sorted(gauges):
            base = f"{PREFIX}_{name}"
            lines.extend(_header(base, name, "gauge"))
            series = gauges[name]
            for key in sorted(series):
                lines.append(f"{base}{_format_labels(key)} {_format_value(series[key])}")
        for name in sorted(histograms):
            base = f"{PREFIX}_{name}"
            lines.extend(_header(base, name, "histogram"))
            for key in sorted(histograms[name]):
                lines.extend(histograms[name][key].render(base, key))
        return lines

    def render(self) -> str:
        lines = self.render_lines()
        return "\n".join(lines) + "\n" if lines else ""

    def summary(self) -> dict[str, Any]:
        """JSON-safe digest for /admin/status: totals, series and quantiles."""
        with self._lock:
            counters = {name: dict(series) for name, series in self._counters.items()}
            histograms = {
                name: dict(series) for name, series in self._histograms.items()
            }
        payload: dict[str, Any] = {"counters": {}, "histograms": {}}
        for name in sorted(counters):
            series = counters[name]
            payload["counters"][name] = {
                "total": round(sum(series.values()), 6),
                "series": [
                    {"labels": dict(key), "value": round(value, 6)}
                    for key, value in sorted(series.items())
                ],
            }
        for name in sorted(histograms):
            payload["histograms"][name] = {
                "series": [
                    {"labels": dict(key), **hist.digest()}
                    for key, hist in sorted(histograms[name].items())
                ],
            }
        return payload

    def reset(self) -> None:
        """Drop every series and the caller label map. Tests use it; nothing else."""
        with self._lock:
            self._counters.clear()
            self._gauges.clear()
            self._histograms.clear()
            self._buckets.clear()
            self._clients.clear()


REGISTRY = Registry()

# Convenience aliases on the process-wide registry.
incr = REGISTRY.incr
observe = REGISTRY.observe
counter = REGISTRY.counter
histogram_count = REGISTRY.histogram_count
gauge = REGISTRY.gauge
set_gauge = REGISTRY.set_gauge
client_label = REGISTRY.client_label
render = REGISTRY.render
render_lines = REGISTRY.render_lines
summary = REGISTRY.summary


# -- recording helpers ----------------------------------------------------- #
# One function per bottleneck, so a call site reads as the number it measures.
def observe_ttft(seconds: Any, *, model: str | None = None,
                 priority: str | None = None) -> None:
    """Record time to first relayed byte."""
    REGISTRY.observe(TTFT_SECONDS, seconds, model=model, priority=priority)


def observe_upstream_duration(seconds: Any, *, model: str | None = None,
                              status_class: str | None = None) -> None:
    """Record the full duration of one upstream exchange."""
    REGISTRY.observe(UPSTREAM_DURATION_SECONDS, seconds, model=model,
                     status_class=status_class)


def observe_queue_wait(seconds: Any, *, priority: str | None = None) -> None:
    """Record how long a request waited for an admission slot."""
    REGISTRY.observe(QUEUE_WAIT_SECONDS, seconds, priority=priority)


def observe_wake_duration(seconds: Any, *, kind: str = "cold") -> None:
    """Record a backend wake, from plug on (or probe) to first healthy answer."""
    REGISTRY.observe(WAKE_DURATION_SECONDS, seconds, kind=kind)


def record_queue_timeout(*, priority: str = "low") -> None:
    """A request gave up waiting for an admission slot."""
    REGISTRY.incr(QUEUE_TIMEOUTS_TOTAL, priority=priority)


def record_model_switch(model: str, *, cause: str = "request") -> None:
    """The backend was asked for a different model than the one it held."""
    REGISTRY.incr(MODEL_SWITCHES_TOTAL, model=model, cause=cause)


def record_request(*, model: str | None = None, priority: str = "high",
                   status_class: str = "unknown") -> None:
    """One admitted request, labelled by model, priority and status class."""
    REGISTRY.incr(REQUESTS_TOTAL, model=model or "unknown", priority=priority,
                  status_class=status_class)


def record_backend_error(*, where: str) -> None:
    """One backend failure, labelled by call site (``wake``, ``stream``, ...)."""
    REGISTRY.incr(BACKEND_ERRORS_TOTAL, where=where)


def record_batch_item(*, model: str | None = None, status: str = "completed") -> None:
    """One batch item finished, labelled by model and outcome."""
    REGISTRY.incr(BATCH_REQUESTS_TOTAL, model=model or "unknown", status=status)


def record_auth_reject(*, method: Any, path: Any, status: Any = 401) -> None:
    """One request refused by gateway authentication before any caller is known.

    The refusal returns before RequestTrace exists, so without this counter and
    WARNING line a rotated or mismatched key is completely silent. Only the
    request shape is recorded: never the Authorization header or any part of
    the presented token. ``status`` is 401 for HTTP or the 1008 WebSocket close
    code on the Realtime routes.
    """
    REGISTRY.incr(AUTH_REJECTS_TOTAL)
    LOG.warning(
        "auth_rejected method=%s path=%s status=%s",
        _plain(method, MAX_CLIENT_CHARS),
        _plain(path, MAX_PATH_CHARS),
        _plain(status, 8),
    )


# -- caller attribution ---------------------------------------------------- #
class _CallerLog:
    """The last caller seen, and a bounded ring buffer of recent requests.

    /admin/status is read by a Home Assistant ``rest:`` sensor, so this holds
    plain JSON-safe values only: no keys, no headers, no request bodies.
    """

    def __init__(self, size: int = RECENT_REQUESTS) -> None:
        self._lock = threading.Lock()
        self._recent: deque[dict[str, Any]] = deque(maxlen=max(1, int(size)))
        self.last_caller: str | None = None
        self.last_model: str | None = None
        self.last_request_at: float | None = None

    def record(self, at_s: float, entry: dict[str, Any]) -> None:
        with self._lock:
            self._recent.append(entry)
            self.last_caller = entry.get("client")
            self.last_model = entry.get("model")
            self.last_request_at = at_s

    def snapshot(self) -> dict[str, Any]:
        with self._lock:
            return {
                "last_caller": self.last_caller,
                "last_model": self.last_model,
                "last_request_at": _iso(self.last_request_at),
                "recent_requests": [dict(item) for item in self._recent],
            }

    def clear(self) -> None:
        with self._lock:
            self._recent.clear()
            self.last_caller = None
            self.last_model = None
            self.last_request_at = None


RECENT = _CallerLog()


def reset() -> None:
    """Drop every series and the caller log. Tests use it; nothing else should."""
    REGISTRY.reset()
    RECENT.clear()


def caller_snapshot() -> dict[str, Any]:
    """``last_caller``/``last_model``/``last_request_at``/``recent_requests``."""
    return RECENT.snapshot()


def recent_requests() -> list[dict[str, Any]]:
    """The ring buffer alone, oldest first."""
    return RECENT.snapshot()["recent_requests"]


class RequestTrace:
    """One proxied request, attributed to a caller and logged exactly once.

    ``finish()`` is idempotent on purpose. A plain response is closed by the
    proxy route, a streamed one by ``_tracked`` when the last chunk lands, and
    the early refusals close themselves with their status code; whichever path
    runs first wins, so /metrics, the Loki line and the ring buffer cannot
    disagree or double-count one request.
    """

    __slots__ = ("client", "duration_s", "finished", "model", "path", "priority",
                 "started", "status", "stream", "ttft_s")

    def __init__(self, *, client: str, path: str = "", priority: str = "high",
                 model: str | None = None, stream: bool = False) -> None:
        self.client = client
        self.path = path
        self.priority = priority
        self.model = model
        self.stream = bool(stream)
        self.started = time.monotonic()
        self.ttft_s: float | None = None
        self.status: int | None = None
        self.duration_s = 0.0
        self.finished = False

    def note_ttft(self, seconds: Any) -> None:
        """First upstream byte, as the client felt it."""
        try:
            value = float(seconds)
        except (TypeError, ValueError):
            return
        if math.isfinite(value):
            self.ttft_s = max(0.0, value)

    def note_status(self, status: Any) -> None:
        """HTTP status the caller will see; None while the upstream never answered."""
        try:
            self.status = int(status)
        except (TypeError, ValueError):
            self.status = None

    def finish(self, status: Any = None) -> dict[str, Any] | None:
        """Close the request once: counter, gauge, log line and ring buffer."""
        if status is not None:
            self.note_status(status)
        if self.finished:
            return None
        self.finished = True
        self.duration_s = max(0.0, time.monotonic() - self.started)
        client = REGISTRY.client_label(self.client)
        model = _model_label(self.model)
        model_text = _plain(model)
        epoch = time.time()
        REGISTRY.incr(REQUESTS_BY_CLIENT_TOTAL, client=client, model=model,
                      priority=self.priority, status_class=status_class(self.status))
        REGISTRY.set_gauge(LAST_REQUEST_TIMESTAMP_SECONDS, epoch, client=client,
                           model=model)
        entry = {
            "at": _iso(epoch) or "",
            "client": client,
            "model": model_text,
            "priority": _plain(self.priority),
            "path": _plain(self.path, MAX_PATH_CHARS),
            "status": self.status,
            "stream": self.stream,
            "ttft_s": None if self.ttft_s is None else round(self.ttft_s, 3),
            "duration_s": round(self.duration_s, 3),
        }
        RECENT.record(epoch, entry)
        LOG.info(
            "request client=%s priority=%s model=%s path=%s status=%s stream=%s "
            "ttft_s=%s duration_s=%s",
            _plain(client, MAX_CLIENT_CHARS), entry["priority"], model_text,
            entry["path"], "none" if self.status is None else self.status,
            "true" if self.stream else "false",
            "na" if self.ttft_s is None else f"{self.ttft_s:.3f}",
            f"{self.duration_s:.3f}",
        )
        return entry
