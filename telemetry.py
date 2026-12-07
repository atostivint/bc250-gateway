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

One name is deliberately not ``requests_total``: ``metrics.py`` already exposes
``bc250_gateway_requests_total`` with a ``priority`` label only, and Prometheus
rejects a family whose series disagree on label names (and a duplicated TYPE
line breaks the scrape outright).  The per-model breakdown therefore lands in
``bc250_gateway_requests_by_model_total``; the priority-only counter is left
exactly as it was.
"""

from __future__ import annotations

import math
import threading
from typing import Any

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
})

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
        self._histograms: dict[str, dict[_Labels, Histogram]] = {}
        self._buckets: dict[str, tuple[float, ...]] = {}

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

    def names(self) -> list[str]:
        with self._lock:
            return sorted({*self._counters, *self._histograms})

    def render_lines(self) -> list[str]:
        """Prometheus exposition lines for every series held right now."""
        with self._lock:
            counters = {name: dict(series) for name, series in self._counters.items()}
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
        """Drop every series. Tests use it; nothing else should need it."""
        with self._lock:
            self._counters.clear()
            self._histograms.clear()
            self._buckets.clear()


REGISTRY = Registry()

# Convenience aliases on the process-wide registry.
incr = REGISTRY.incr
observe = REGISTRY.observe
counter = REGISTRY.counter
histogram_count = REGISTRY.histogram_count
reset = REGISTRY.reset
summary = REGISTRY.summary
render = REGISTRY.render
render_lines = REGISTRY.render_lines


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
