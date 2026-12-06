#!/usr/bin/env python3
"""Tests for bc250-gateway 0.1.14 features."""
from __future__ import annotations

import asyncio
import json
import pathlib
import sys
import tempfile
import unittest

import httpx
from fastapi.testclient import TestClient

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
import gateway  # noqa: E402


class Features0114Test(unittest.TestCase):
    def test_no_wake_header_rejects_when_asleep(self) -> None:
        cfg = gateway.Config()
        cfg.backend_url = "http://127.0.0.1:1"
        gw = gateway.Gateway(cfg)
        gw.state = "asleep"
        gw._models_cache = {"data": [{"id": "Qwen3.5-4B-Q6_K"}]}
        app = gateway.build_app(gw)

        with TestClient(app) as client:
            r = client.post(
                "/v1/chat/completions",
                headers={"X-BC250-No-Wake": "1"},
                json={"model": "Qwen3.5-4B-Q6_K", "messages": [{"role": "user", "content": "hi"}]},
            )
            self.assertEqual(r.status_code, 503)
            self.assertEqual(gw.no_wake_rejects, 1)
            self.assertEqual(gw.wakes, 0)

            m = client.get("/metrics")
            self.assertEqual(m.status_code, 200)
            self.assertIn("bc250_gateway_no_wake_rejects_total 1", m.text)

    def test_diagnostic_headers_and_priority_model_routing(self) -> None:
        captured: list[dict[str, object]] = []

        async def mock_handler(request: httpx.Request) -> httpx.Response:
            captured.append({"url": str(request.url), "body": request.content.decode()})
            return httpx.Response(200, json={"id": "ok", "choices": []})

        cfg = gateway.Config(
            backend_slots=2,
            low_slots=1,
            low_models={"Qwen2.5-VL-7B-Instruct-Q4_K_M"},
        )
        gw = gateway.Gateway(cfg)
        gw.state = "ready"
        gw.ready_since = 1.0
        gw._models_cache = {
            "data": [
                {"id": "Qwen2.5-VL-7B-Instruct-Q4_K_M"},
                {"id": "Qwen3.5-4B-Q6_K"},
            ]
        }
        gw._client = httpx.AsyncClient(transport=httpx.MockTransport(mock_handler))
        app = gateway.build_app(gw)

        with TestClient(app) as client:
            r_low = client.post(
                "/v1/chat/completions",
                json={"model": "Qwen2.5-VL-7B-Instruct-Q4_K_M", "messages": []},
            )
            self.assertEqual(r_low.status_code, 200)
            self.assertEqual(r_low.headers.get("x-bc250-state"), "ready")
            self.assertEqual(r_low.headers.get("x-bc250-wake-ms"), "0")
            self.assertEqual(gw.requests_by_priority["low"], 1)

            r_hdr_high = client.post(
                "/v1/chat/completions",
                headers={"X-BC250-Priority": "high"},
                json={"model": "Qwen2.5-VL-7B-Instruct-Q4_K_M", "messages": []},
            )
            self.assertEqual(r_hdr_high.status_code, 200)
            self.assertEqual(gw.requests_by_priority["high"], 1)

            r_hdr_low = client.post(
                "/v1/chat/completions",
                headers={"X-BC250-Priority": "low"},
                json={"model": "Qwen3.5-4B-Q6_K", "messages": []},
            )
            self.assertEqual(r_hdr_low.status_code, 200)
            self.assertEqual(gw.requests_by_priority["low"], 2)

            metrics = client.get("/metrics").text
            self.assertIn('bc250_gateway_requests_total{priority="low"} 2', metrics)
            self.assertIn('bc250_gateway_requests_total{priority="high"} 1', metrics)
            self.assertIn('bc250_gateway_queue_waiting{priority="high"} 0', metrics)

    def test_adaptive_idle_timeout(self) -> None:
        cfg = gateway.Config(
            idle_timeout=900.0,
            low_idle_timeout=180.0,
            night_idle_timeout=300.0,
            night_hours=(23, 7),
        )
        gw = gateway.Gateway(cfg)
        gw.ready_since = 100.0
        gw.last_high_request = 50.0
        gw.last_low_request = 120.0

        self.assertEqual(gw.effective_idle_timeout(local_hour=14), 180.0)
        self.assertEqual(gw.effective_idle_timeout(local_hour=2), 180.0)

        gw.last_high_request = 130.0
        self.assertEqual(gw.effective_idle_timeout(local_hour=14), 900.0)
        self.assertEqual(gw.effective_idle_timeout(local_hour=2), 300.0)
        self.assertEqual(gw.effective_idle_timeout(local_hour=23), 300.0)
        self.assertEqual(gw.effective_idle_timeout(local_hour=7), 900.0)

    def test_speech_on_demand_and_stop_for_large_models(self) -> None:
        calls: list[str] = []

        async def test_flow() -> None:
            cfg = gateway.Config(
                speech_start_command=["start-cmd"],
                speech_stop_command=["stop-cmd"],
                speech_idle_timeout=10.0,
                speech_stop_for_models={"gemma-4-26B-A4B-it-UD-Q3_K_XL"},
            )
            gw = gateway.Gateway(cfg)
            gw.state = "ready"
            gw._models_cache = {"data": [{"id": "gemma-4-26B-A4B-it-UD-Q3_K_XL"}]}

            async def fake_run(argv: list[str], timeout: float) -> int:
                calls.append(argv[0])
                return 0

            async def mock_handler(request: httpx.Request) -> httpx.Response:
                return httpx.Response(200, json={"ok": True})

            gw._run = fake_run  # type: ignore[method-assign]
            gw._client = httpx.AsyncClient(transport=httpx.MockTransport(mock_handler))

            self.assertTrue(await gw.ensure_speech_started())
            self.assertTrue(gw.speech_running)
            self.assertEqual(calls, ["start-cmd"])

            # Cannot stop while session active
            gw.active_speech_sessions = 1
            self.assertFalse(await gw.stop_speech_if_running("blocked"))
            self.assertTrue(gw.speech_running)

            gw.active_speech_sessions = 0
            app = gateway.build_app(gw)
            with TestClient(app) as client:
                r = client.post(
                    "/v1/chat/completions",
                    json={"model": "gemma-4-26B-A4B-it-UD-Q3_K_XL", "messages": []},
                )
                self.assertEqual(r.status_code, 200)
            self.assertIn("stop-cmd", calls)
            self.assertFalse(gw.speech_running)

        asyncio.run(test_flow())

    def test_admin_wake_prewarm_and_post_wake_check(self) -> None:
        seen_prewarm: list[dict[str, object]] = []

        async def mock_handler(request: httpx.Request) -> httpx.Response:
            if request.url.path == "/health":
                return httpx.Response(200, json={"status": "ok"})
            if request.url.path == "/v1/chat/completions":
                seen_prewarm.append(json.loads(request.content.decode()))
                return httpx.Response(200, json={"choices": []})
            return httpx.Response(404)

        cfg = gateway.Config(
            wake_command=["wake-cmd"],
            post_wake_check_command=["check-uma"],
        )
        gw = gateway.Gateway(cfg)
        gw._models_cache = {"data": [{"id": "Qwen3.5-4B-Q6_K"}]}
        gw._client = httpx.AsyncClient(transport=httpx.MockTransport(mock_handler))

        async def fake_run(argv: list[str], timeout: float) -> int:
            if argv[0] == "check-uma":
                raise gateway.PowerError("UMA mismatch 8192M")
            return 0

        gw._run = fake_run  # type: ignore[method-assign]
        app = gateway.build_app(gw)

        with TestClient(app) as client:
            r = client.post("/admin/wake?model=Qwen3.5-4B-Q6_K&wait=1")
            self.assertEqual(r.status_code, 200)
            data = r.json()
            self.assertTrue(data["ok"])
            self.assertEqual(data["prewarm"], "done")
            self.assertEqual(len(seen_prewarm), 1)
            self.assertEqual(seen_prewarm[0]["model"], "Qwen3.5-4B-Q6_K")
            self.assertEqual(seen_prewarm[0]["max_tokens"], 1)

            r_unk = client.post("/admin/wake?model=missing-model")
            self.assertEqual(r_unk.status_code, 200)
            self.assertEqual(r_unk.json()["prewarm"], "unknown_model")

            # post_wake_check_command failed asynchronously -> warning exposed
            st = client.get("/admin/status").json()
            self.assertIn("UMA mismatch", st.get("post_wake_warning") or "")
            metrics = client.get("/metrics").text
            self.assertIn("bc250_gateway_uma_warning 1", metrics)

    def test_config_load_new_sections(self) -> None:
        toml_text = """
[queue]
backend_slots = 2
low_models = ["Qwen2.5-VL-7B-Instruct-Q4_K_M"]

[speech]
base_url = "ws://10.0.0.10:8765"
start_command = ["ssh", "host", "start"]
stop_command = ["ssh", "host", "stop"]
command_timeout = 25.0
idle_timeout = 240.0
stop_for_models = ["gemma-4-26B-A4B-it-UD-Q3_K_XL"]

[wake]
command = ["plug", "on"]
post_wake_check_command = ["ssh", "host", "check"]
post_wake_check_timeout = 12.0

[shutdown]
idle_timeout = 900.0
low_idle_timeout = 180.0
night_idle_timeout = 300.0
night_hours = [0, 7]
"""
        with tempfile.TemporaryDirectory() as tmp:
            p = pathlib.Path(tmp) / "c.toml"
            p.write_text(toml_text, encoding="utf-8")
            cfg = gateway.Config.load(str(p))
            self.assertEqual(cfg.low_models, {"Qwen2.5-VL-7B-Instruct-Q4_K_M"})
            self.assertEqual(cfg.speech_start_command, ["ssh", "host", "start"])
            self.assertEqual(cfg.speech_stop_command, ["ssh", "host", "stop"])
            self.assertEqual(cfg.speech_command_timeout, 25.0)
            self.assertEqual(cfg.speech_idle_timeout, 240.0)
            self.assertEqual(cfg.speech_stop_for_models, {"gemma-4-26B-A4B-it-UD-Q3_K_XL"})
            self.assertEqual(cfg.post_wake_check_command, ["ssh", "host", "check"])
            self.assertEqual(cfg.post_wake_check_timeout, 12.0)
            self.assertEqual(cfg.low_idle_timeout, 180.0)
            self.assertEqual(cfg.night_idle_timeout, 300.0)
            self.assertEqual(cfg.night_hours, (0, 7))

    def test_park_timeout_zero_floored_for_low_client(self) -> None:
        """park_timeout = 0 avec un client low : plancher MIN_LOW_PARK_TIMEOUT_S.

        Attendre indéfiniment maintiendrait la carte éveillée pour une requête
        qui ne peut pas avancer : Config.load ramène 0 au plancher de 1 s dès
        qu'un client low est déclaré et que la file est active.
        """
        toml_text = """
[queue]
backend_slots = 2
park_timeout = 0

[[gateway.clients]]
key = "sk-low"
name = "insight"
priority = "low"
"""
        with tempfile.TemporaryDirectory() as tmp:
            p = pathlib.Path(tmp) / "c.toml"
            p.write_text(toml_text, encoding="utf-8")
            cfg = gateway.Config.load(str(p))
            self.assertEqual(gateway.MIN_LOW_PARK_TIMEOUT_S, 1.0)
            self.assertEqual(cfg.park_timeout, gateway.MIN_LOW_PARK_TIMEOUT_S)
            gw = gateway.Gateway(cfg)
            self.assertEqual(gw.sched.park_timeout, 1.0)

    def test_low_batch_window_clamped_to_interval(self) -> None:
        """low_batch_window_s > low_batch_interval_s : fenêtre ramenée à l'intervalle.

        Une fenêtre plus longue que son intervalle ne se refermerait jamais et
        laisserait la priorité basse entrer en permanence.
        """
        toml_text = """
[queue]
low_batch_window_s = 900
low_batch_interval_s = 600
"""
        with tempfile.TemporaryDirectory() as tmp:
            p = pathlib.Path(tmp) / "c.toml"
            p.write_text(toml_text, encoding="utf-8")
            cfg = gateway.Config.load(str(p))
            self.assertEqual(cfg.low_batch_window_s, 600.0)
            self.assertEqual(cfg.low_batch_interval_s, 600.0)


if __name__ == "__main__":
    unittest.main()
