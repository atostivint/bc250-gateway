"""Prometheus text exposition rendering for bc250-gateway.

The gateway's own state gauges and counters are rendered here from ``gw``; the
latency and error series measured at call sites come from ``telemetry`` (see
telemetry.py) and are appended verbatim, so a new series never needs an edit in
this file.
"""

from __future__ import annotations

import time
from typing import Any

import telemetry


def _render_metrics(gw: Any) -> str:
    now = time.monotonic()
    off_peak_active, _off_peak_source = gw.off_peak_now()
    idle_for = (
        max(0.0, now - max(gw.last_real_request, gw.ready_since))
        if gw.state == "ready"
        else 0.0
    )
    lines = [
        "# HELP bc250_gateway_state Current backend state (1 for active state).",
        "# TYPE bc250_gateway_state gauge",
    ]
    for st in ("asleep", "waking", "ready", "sleeping"):
        lines.append(f'bc250_gateway_state{{state="{st}"}} {1 if gw.state == st else 0}')
    lines.extend([
        "# HELP bc250_gateway_wakes_total Total cold/warm wakes completed.",
        "# TYPE bc250_gateway_wakes_total counter",
        f"bc250_gateway_wakes_total {gw.wakes}",
        "# HELP bc250_gateway_sleeps_total Total graceful shutdowns completed.",
        "# TYPE bc250_gateway_sleeps_total counter",
        f"bc250_gateway_sleeps_total {gw.sleeps}",
        "# HELP bc250_gateway_wake_failures_total Consecutive wake failures.",
        "# TYPE bc250_gateway_wake_failures_total gauge",
        f"bc250_gateway_wake_failures_total {gw.consecutive_wake_failures}",
        "# HELP bc250_gateway_unknown_model_rejects_total Requests rejected for unknown model without waking.",
        "# TYPE bc250_gateway_unknown_model_rejects_total counter",
        f"bc250_gateway_unknown_model_rejects_total {gw.unknown_model_rejects}",
        "# HELP bc250_gateway_no_wake_rejects_total Requests rejected due to X-BC250-No-Wake.",
        "# TYPE bc250_gateway_no_wake_rejects_total counter",
        f"bc250_gateway_no_wake_rejects_total {gw.no_wake_rejects}",
        "# HELP bc250_gateway_last_wake_duration_seconds Duration of the most recent wake in seconds.",
        "# TYPE bc250_gateway_last_wake_duration_seconds gauge",
        f"bc250_gateway_last_wake_duration_seconds {gw.last_wake_duration_s}",
        "# HELP bc250_gateway_active_requests Requests currently in flight or parked.",
        "# TYPE bc250_gateway_active_requests gauge",
        f"bc250_gateway_active_requests {gw.active_requests}",
        "# HELP bc250_gateway_active_speech_sessions Active Realtime WebSocket sessions.",
        "# TYPE bc250_gateway_active_speech_sessions gauge",
        f"bc250_gateway_active_speech_sessions {gw.active_speech_sessions}",
        "# HELP bc250_gateway_pending_speech_sessions Speech-server bridges waiting for the server to listen.",
        "# TYPE bc250_gateway_pending_speech_sessions gauge",
        f"bc250_gateway_pending_speech_sessions {gw.pending_speech_sessions}",
        "# HELP bc250_gateway_speech_holds Realtime audio sessions holding the card (pending or active).",
        "# TYPE bc250_gateway_speech_holds gauge",
        f"bc250_gateway_speech_holds {gw.speech_holds}",
        "# HELP bc250_gateway_speech_running Whether on-demand speech service was started.",
        "# TYPE bc250_gateway_speech_running gauge",
        f"bc250_gateway_speech_running {1 if gw.speech_running else 0}",
        "# HELP bc250_gateway_keep_awake Whether keep-awake is active.",
        "# TYPE bc250_gateway_keep_awake gauge",
        f"bc250_gateway_keep_awake {1 if gw.keep_awake() else 0}",
        "# HELP bc250_gateway_maintenance Whether maintenance mode is active.",
        "# TYPE bc250_gateway_maintenance gauge",
        f"bc250_gateway_maintenance {1 if gw.maintenance.enabled else 0}",
        "# HELP bc250_gateway_maintenance_deferred_rejects_total Requests deferred by maintenance.",
        "# TYPE bc250_gateway_maintenance_deferred_rejects_total counter",
        f"bc250_gateway_maintenance_deferred_rejects_total {gw.maintenance_deferred_rejects}",
        "# HELP bc250_gateway_idle_seconds Seconds since last real request while ready.",
        "# TYPE bc250_gateway_idle_seconds gauge",
        f"bc250_gateway_idle_seconds {idle_for:.1f}",
        "# HELP bc250_gateway_uma_warning Whether the latest post-wake check failed.",
        "# TYPE bc250_gateway_uma_warning gauge",
        f"bc250_gateway_uma_warning {1 if gw.post_wake_warning else 0}",
        "# HELP bc250_gateway_requests_total Proxied requests admitted by priority.",
        "# TYPE bc250_gateway_requests_total counter",
        f'bc250_gateway_requests_total{{priority="high"}} {gw.requests_by_priority["high"]}',
        f'bc250_gateway_requests_total{{priority="low"}} {gw.requests_by_priority["low"]}',
        "# HELP bc250_gateway_low_deferred_rejects_total Low-priority requests deferred "
        "by off-peak or batch scheduling.",
        "# TYPE bc250_gateway_low_deferred_rejects_total counter",
        f"bc250_gateway_low_deferred_rejects_total {gw.low_deferred_rejects}",
        (
            "# HELP bc250_gateway_off_peak Whether the off-peak schedule currently "
            "allows low-priority work. With queue.low_allow_when_awake = true low "
            "work is also admitted outside the schedule while the backend is awake, "
            "so 0 here does not mean low work is refused."
        ),
        "# TYPE bc250_gateway_off_peak gauge",
        f"bc250_gateway_off_peak {1 if off_peak_active else 0}",
    ])
    if gw.sched.enabled:
        snap = gw.sched.snapshot()
        lines.extend([
            "# HELP bc250_gateway_queue_waiting Requests waiting in admission queue.",
            "# TYPE bc250_gateway_queue_waiting gauge",
            f'bc250_gateway_queue_waiting{{priority="high"}} {snap["waiting_high"]}',
            f'bc250_gateway_queue_waiting{{priority="low"}} {snap["waiting_low"]}',
            "# HELP bc250_gateway_queue_in_flight Requests holding an admission slot.",
            "# TYPE bc250_gateway_queue_in_flight gauge",
            f'bc250_gateway_queue_in_flight{{priority="high"}} {snap["running_high"]}',
            f'bc250_gateway_queue_in_flight{{priority="low"}} {snap["running_low"]}',
        ])
    # Cascade routing (opt-in): virtual alias outcomes and escalation reasons.
    cascade = getattr(gw, "cascade", None)
    if cascade is not None:
        snap = cascade.snapshot()
        st = snap["stats"]
        lines.extend([
            "# HELP bc250_gateway_cascade_enabled Whether cascade routing is enabled.",
            "# TYPE bc250_gateway_cascade_enabled gauge",
            f"bc250_gateway_cascade_enabled {1 if snap['enabled'] else 0}",
            "# HELP bc250_gateway_cascade_requests_total Virtual alias requests resolved, by outcome.",
            "# TYPE bc250_gateway_cascade_requests_total counter",
            f'bc250_gateway_cascade_requests_total{{outcome="fast_ok"}} {st["fast_ok"]}',
            f'bc250_gateway_cascade_requests_total{{outcome="escalated"}} {st["escalated"]}',
            f'bc250_gateway_cascade_requests_total{{outcome="direct_heavy"}} {st["direct_heavy"]}',
            "# HELP bc250_gateway_cascade_escalations_total Fast-level escalations, by reason.",
            "# TYPE bc250_gateway_cascade_escalations_total counter",
        ])
        reasons = st["escalated_by_reason"]
        if not reasons:
            lines.append('bc250_gateway_cascade_escalations_total{reason="none"} 0')
        else:
            for reason in sorted(reasons):
                lines.append(
                    f'bc250_gateway_cascade_escalations_total{{reason="{reason}"}} {reasons[reason]}')
    # Post-wake warmup (opt-in): state, outcomes and last duration.
    warmup = getattr(gw, "warmup", None)
    if warmup is not None:
        snap = warmup.snapshot()
        st = snap["stats"]
        lines.extend([
            "# HELP bc250_gateway_warmup_enabled Whether post-wake warmup is enabled.",
            "# TYPE bc250_gateway_warmup_enabled gauge",
            f"bc250_gateway_warmup_enabled {1 if snap['enabled'] else 0}",
            "# HELP bc250_gateway_warmup_state Current warmup state (1 for active state).",
            "# TYPE bc250_gateway_warmup_state gauge",
        ])
        for state_name in ("idle", "in_progress", "done", "skipped", "cancelled", "error"):
            lines.append(
                f'bc250_gateway_warmup_state{{state="{state_name}"}} '
                f"{1 if snap['state'] == state_name else 0}"
            )
        last = snap["last_duration_s"]
        lines.extend([
            "# HELP bc250_gateway_warmup_starts_total Post-wake warmup attempts started.",
            "# TYPE bc250_gateway_warmup_starts_total counter",
            f"bc250_gateway_warmup_starts_total {st['starts']}",
            "# HELP bc250_gateway_warmup_runs_total Post-wake warmup outcomes.",
            "# TYPE bc250_gateway_warmup_runs_total counter",
            f'bc250_gateway_warmup_runs_total{{outcome="done"}} {st["done"]}',
            f'bc250_gateway_warmup_runs_total{{outcome="skipped"}} {st["skipped"]}',
            f'bc250_gateway_warmup_runs_total{{outcome="cancelled"}} {st["cancelled"]}',
            f'bc250_gateway_warmup_runs_total{{outcome="error"}} {st["errors"]}',
            ("# HELP bc250_gateway_warmup_last_duration_seconds Duration of the last "
             "warmup in seconds (0 when none finished)."),
            "# TYPE bc250_gateway_warmup_last_duration_seconds gauge",
            f"bc250_gateway_warmup_last_duration_seconds {last if last is not None else 0.0}",
        ])
    # Bottleneck series (ttft, upstream duration, queue wait/timeouts, wake
    # duration, model switches, per-model requests, backend errors, batch_*).
    lines.extend(telemetry.render_lines())
    return "\n".join(lines) + "\n"
