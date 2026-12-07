"""Tests for O1 observability: telemetry series, /metrics and /admin/status.

Covers the recording helpers, the Prometheus text exposition and the JSON
digest, including the exposition rules Prometheus actually enforces (one
TYPE line per family, cumulative buckets, escaped label values).
"""
from __future__ import annotations

import contextlib
import math
import pathlib
import sys
import tempfile
import threading

import pytest
from fastapi.testclient import TestClient

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
import gateway
import telemetry


@contextlib.contextmanager
def fresh():
    """Empty registry for the duration of a test."""
    telemetry.reset()
    try:
        yield telemetry
    finally:
        telemetry.reset()


@contextlib.contextmanager
def make_app():
    telemetry.reset()
    with tempfile.TemporaryDirectory() as tmp:
        root = pathlib.Path(tmp)
        cfg = gateway.Config(
            models_cache=str(root / "models.json"),
            keepawake_file=str(root / "keep-awake"),
        )
        gw = gateway.Gateway(cfg)
        gw._models_cache = {"data": [{"id": "high-model"}]}
        app = gateway.build_app(gw)
        try:
            with TestClient(app) as client:
                yield gw, client
        finally:
            telemetry.reset()


# --------------------------------------------------------------------------- #
# status_class
# --------------------------------------------------------------------------- #
def test_status_class_mapping() -> None:
    assert telemetry.status_class(200) == "2xx"
    assert telemetry.status_class(201) == "2xx"
    assert telemetry.status_class(404) == "4xx"
    assert telemetry.status_class(503) == "5xx"
    assert telemetry.status_class(100) == "1xx"
    assert telemetry.status_class(0) == "unknown"
    assert telemetry.status_class(999) == "unknown"
    assert telemetry.status_class(None) == "unknown"
    assert telemetry.status_class("not-a-code") == "unknown"
    assert telemetry.status_class(204.9) == "2xx"


# --------------------------------------------------------------------------- #
# counters
# --------------------------------------------------------------------------- #
def test_counters_accumulate_per_label_set() -> None:
    with fresh():
        telemetry.record_request(model="a", priority="high", status_class="2xx")
        telemetry.record_request(model="a", priority="high", status_class="2xx")
        telemetry.record_request(model="a", priority="low", status_class="4xx")
        assert telemetry.counter(
            telemetry.REQUESTS_TOTAL, model="a", priority="high", status_class="2xx"
        ) == 2.0
        assert telemetry.counter(
            telemetry.REQUESTS_TOTAL, model="a", priority="low", status_class="4xx"
        ) == 1.0
        # An unseen label set reads as zero instead of raising.
        assert telemetry.counter(
            telemetry.REQUESTS_TOTAL, model="b", priority="high", status_class="2xx"
        ) == 0.0


def test_requests_total_renders_model_priority_status_class() -> None:
    with fresh():
        telemetry.record_request(model="m1", priority="high", status_class="2xx")
        telemetry.record_request(model="m1", priority="low", status_class="5xx")
        rendered = telemetry.render()
        assert (
            'bc250_gateway_requests_by_model_total{model="m1",priority="high",status_class="2xx"} 1'
            in rendered
        )
        assert (
            'bc250_gateway_requests_by_model_total{model="m1",priority="low",status_class="5xx"} 1'
            in rendered
        )
        assert "# TYPE bc250_gateway_requests_by_model_total counter" in rendered


def test_unknown_model_is_labelled_explicitly() -> None:
    with fresh():
        telemetry.record_request(priority="high", status_class="2xx")
        assert 'model="unknown"' in telemetry.render()


def test_backend_errors_and_model_switches() -> None:
    with fresh():
        telemetry.record_backend_error(where="wake")
        telemetry.record_backend_error(where="stream")
        telemetry.record_backend_error(where="stream")
        telemetry.record_model_switch("m2", cause="batch")
        rendered = telemetry.render()
        assert 'bc250_gateway_backend_errors_total{where="wake"} 1' in rendered
        assert 'bc250_gateway_backend_errors_total{where="stream"} 2' in rendered
        assert (
            'bc250_gateway_model_switches_total{cause="batch",model="m2"} 1' in rendered
        )


def test_queue_timeouts_counter() -> None:
    with fresh():
        telemetry.record_queue_timeout(priority="low")
        telemetry.record_queue_timeout(priority="low")
        telemetry.record_queue_timeout(priority="high")
        rendered = telemetry.render()
        assert 'bc250_gateway_queue_timeouts_total{priority="low"} 2' in rendered
        assert 'bc250_gateway_queue_timeouts_total{priority="high"} 1' in rendered


def test_batch_counter_family_is_rendered_by_the_generic_path() -> None:
    with fresh():
        telemetry.record_batch_item(model="m1", status="completed")
        telemetry.record_batch_item(model="m1", status="failed")
        telemetry.incr("batch_items_in_flight", model="m1")
        rendered = telemetry.render()
        assert (
            'bc250_gateway_batch_requests_total{model="m1",status="completed"} 1'
            in rendered
        )
        assert (
            'bc250_gateway_batch_requests_total{model="m1",status="failed"} 1' in rendered
        )
        assert 'bc250_gateway_batch_items_in_flight{model="m1"} 1' in rendered


def test_incr_rejects_non_numeric_amount() -> None:
    with fresh():
        telemetry.incr(telemetry.QUEUE_TIMEOUTS_TOTAL, "bogus", priority="low")
        telemetry.incr(telemetry.QUEUE_TIMEOUTS_TOTAL, math.nan, priority="low")
        assert telemetry.counter(telemetry.QUEUE_TIMEOUTS_TOTAL, priority="low") == 0.0
        telemetry.incr(telemetry.QUEUE_TIMEOUTS_TOTAL, 2.5, priority="low")
        assert telemetry.counter(telemetry.QUEUE_TIMEOUTS_TOTAL, priority="low") == 2.5


def test_counters_are_thread_safe() -> None:
    with fresh():
        threads = [
            threading.Thread(
                target=lambda: [
                    telemetry.record_queue_timeout(priority="low") for _ in range(200)
                ]
            )
            for _ in range(8)
        ]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join()
        assert telemetry.counter(
            telemetry.QUEUE_TIMEOUTS_TOTAL, priority="low"
        ) == 1600.0


# --------------------------------------------------------------------------- #
# histograms
# --------------------------------------------------------------------------- #
def test_histogram_buckets_are_cumulative() -> None:
    with fresh():
        telemetry.observe_ttft(0.05, model="m1", priority="high")
        telemetry.observe_ttft(0.2, model="m1", priority="high")
        telemetry.observe_ttft(7.0, model="m1", priority="high")
        rendered = telemetry.render()
        labels = 'model="m1",priority="high"'
        assert f'bc250_gateway_ttft_seconds_bucket{{le="0.05",{labels}}} 1' in rendered
        assert f'bc250_gateway_ttft_seconds_bucket{{le="0.25",{labels}}} 2' in rendered
        assert f'bc250_gateway_ttft_seconds_bucket{{le="10",{labels}}} 3' in rendered
        assert f'bc250_gateway_ttft_seconds_bucket{{le="+Inf",{labels}}} 3' in rendered
        assert f"bc250_gateway_ttft_seconds_count{{{labels}}} 3" in rendered
        assert f"bc250_gateway_ttft_seconds_sum{{{labels}}} 7.250000" in rendered


def test_histogram_ignores_unusable_observations() -> None:
    with fresh():
        for bad in (math.nan, math.inf, -math.inf, None, "not-a-number"):
            telemetry.observe_ttft(bad, model="m1")
        assert telemetry.histogram_count(telemetry.TTFT_SECONDS, model="m1") == 0
        # A negative duration is a clock artefact: clamp it to zero.
        telemetry.observe_ttft(-3.0, model="m1")
        assert telemetry.histogram_count(telemetry.TTFT_SECONDS, model="m1") == 1
        assert 'bc250_gateway_ttft_seconds_bucket{le="0.005",model="m1"} 1' in (
            telemetry.render()
        )


def test_custom_buckets_apply_to_new_series() -> None:
    with fresh():
        telemetry.REGISTRY.set_buckets(telemetry.QUEUE_WAIT_SECONDS, (1.0, 5.0))
        telemetry.observe_queue_wait(2.0, priority="low")
        rendered = telemetry.render()
        assert 'bc250_gateway_queue_wait_seconds_bucket{le="1",priority="low"} 0' in rendered
        assert 'bc250_gateway_queue_wait_seconds_bucket{le="5",priority="low"} 1' in rendered
        assert 'bc250_gateway_queue_wait_seconds_bucket{le="+Inf",priority="low"} 1' in (
            rendered
        )


def test_quantiles_come_from_buckets() -> None:
    with fresh():
        for _ in range(9):
            telemetry.observe_upstream_duration(0.4, model="m1", status_class="2xx")
        telemetry.observe_upstream_duration(30.0, model="m1", status_class="2xx")
        series = telemetry.summary()["histograms"][telemetry.UPSTREAM_DURATION_SECONDS][
            "series"
        ]
        assert len(series) == 1
        digest = series[0]
        assert digest["labels"] == {"model": "m1", "status_class": "2xx"}
        assert digest["count"] == 10
        assert digest["min_s"] == 0.4
        assert digest["max_s"] == 30.0
        assert digest["p50_s"] == 0.5
        assert digest["p95_s"] == 30.0
        assert digest["sum_s"] == 33.6


def test_quantile_validation_and_empty_histogram() -> None:
    with fresh():
        hist = telemetry.Histogram()
        assert hist.quantile(0.5) == 0.0
        assert hist.digest() == {"count": 0}
        hist.observe(1.0)
        with pytest.raises(ValueError):
            hist.quantile(0.0)


# --------------------------------------------------------------------------- #
# exposition shape
# --------------------------------------------------------------------------- #
def test_type_line_is_emitted_once_per_family() -> None:
    with fresh():
        telemetry.record_request(model="m1", priority="high", status_class="2xx")
        telemetry.record_request(model="m2", priority="low", status_class="4xx")
        telemetry.observe_ttft(0.1, model="m1")
        telemetry.observe_ttft(0.2, model="m2")
        lines = telemetry.render_lines()
        assert lines.count("# TYPE bc250_gateway_requests_by_model_total counter") == 1
        assert lines.count("# TYPE bc250_gateway_ttft_seconds histogram") == 1
        assert lines.count(
            "# HELP bc250_gateway_ttft_seconds Time to first byte relayed from "
            "upstream, in seconds."
        ) == 1


def test_label_values_are_escaped() -> None:
    with fresh():
        telemetry.record_model_switch('we"ird\\model\n2', cause="request")
        rendered = telemetry.render()
        assert 'model="we\\"ird\\\\model\\n2"' in rendered
        assert len(rendered.splitlines()) == 3  # HELP + TYPE + one sample


def test_empty_registry_renders_nothing() -> None:
    with fresh():
        assert telemetry.render_lines() == []
        assert telemetry.render() == ""
        assert telemetry.summary() == {"counters": {}, "histograms": {}}


def test_reset_drops_every_series() -> None:
    with fresh():
        telemetry.record_backend_error(where="wake")
        telemetry.observe_wake_duration(12.0)
        assert telemetry.REGISTRY.names()
        telemetry.reset()
        assert telemetry.REGISTRY.names() == []
        assert telemetry.render() == ""


# --------------------------------------------------------------------------- #
# /metrics and /admin/status
# --------------------------------------------------------------------------- #
def test_metrics_endpoint_exposes_telemetry_and_keeps_gateway_series() -> None:
    with make_app() as (_gw, client):
        telemetry.record_request(model="high-model", priority="high",
                                 status_class="2xx")
        telemetry.observe_ttft(0.125, model="high-model", priority="high")
        telemetry.record_queue_timeout(priority="low")
        telemetry.observe_wake_duration(41.0, kind="cold")
        telemetry.record_backend_error(where="stream")
        telemetry.record_model_switch("high-model", cause="request")
        telemetry.record_batch_item(model="high-model", status="completed")

        response = client.get("/metrics")
        assert response.status_code == 200
        text = response.text
        expected_lines = [
            'bc250_gateway_requests_by_model_total{model="high-model",priority="high"'
            + ',status_class="2xx"} 1',
            'bc250_gateway_queue_timeouts_total{priority="low"} 1',
            'bc250_gateway_backend_errors_total{where="stream"} 1',
            'bc250_gateway_model_switches_total{cause="request",model="high-model"} 1',
            'bc250_gateway_batch_requests_total{model="high-model",status="completed"} 1',
            'bc250_gateway_ttft_seconds_count{model="high-model",priority="high"} 1',
            'bc250_gateway_wake_duration_seconds_count{kind="cold"} 1',
        ]
        for expected in expected_lines:
            assert expected in text, expected
        # Pre-existing gateway series are untouched by the new block.
        assert "# TYPE bc250_gateway_state gauge" in text
        assert "bc250_gateway_wakes_total 0" in text
        assert text.endswith("\n")


def test_metrics_endpoint_has_no_duplicate_families() -> None:
    with make_app() as (_gw, client):
        telemetry.record_request(model="m1", priority="high", status_class="2xx")
        telemetry.record_request(model="m2", priority="low", status_class="4xx")
        telemetry.observe_ttft(0.1, model="m1")
        telemetry.observe_ttft(0.2, model="m2")
        text = client.get("/metrics").text
        type_lines = [line for line in text.splitlines() if line.startswith("# TYPE ")]
        assert len(type_lines) == len(set(type_lines)), type_lines
        assert "# TYPE bc250_gateway_requests_by_model_total counter" in type_lines


def test_admin_status_summarises_telemetry() -> None:
    with make_app() as (_gw, client):
        telemetry.record_request(model="high-model", priority="high",
                                 status_class="2xx")
        telemetry.record_request(model="high-model", priority="high",
                                 status_class="5xx")
        telemetry.observe_ttft(0.125, model="high-model", priority="high")
        telemetry.observe_ttft(0.5, model="high-model", priority="high")

        status = client.get("/admin/status").json()
        digest = status["telemetry"]
        counters = digest["counters"][telemetry.REQUESTS_TOTAL]
        assert counters["total"] == 2.0
        assert {"model": "high-model", "priority": "high", "status_class": "2xx"} in [
            item["labels"] for item in counters["series"]
        ]
        ttft = digest["histograms"][telemetry.TTFT_SECONDS]["series"]
        assert ttft[0]["count"] == 2
        assert ttft[0]["p50_s"] == 0.25
        assert ttft[0]["max_s"] == 0.5
        # The pre-existing status keys still answer.
        assert status["state"] in {"asleep", "waking", "ready", "sleeping"}
        assert "queue" in status


def test_admin_status_is_clean_when_nothing_was_recorded() -> None:
    with make_app() as (_gw, client):
        status = client.get("/admin/status").json()
        assert status["telemetry"] == {"counters": {}, "histograms": {}}
