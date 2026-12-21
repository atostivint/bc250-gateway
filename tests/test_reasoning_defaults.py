#!/usr/bin/env python3
"""Unit tests for the per-model reasoning defaults injected by the gateway."""
import tempfile
import unittest
from pathlib import Path

import gateway


class ReasoningDefaultsTest(unittest.TestCase):
    def setUp(self):
        self.cfg = gateway.Config()
        self.cfg.reasoning_chat_template_disable = {"Qwen3.5-9B-Q4_K_M"}
        self.cfg.reasoning_effort_disable = {"Olala-v1.0-mini-7A1B-q5_k_m"}

    def test_chat_template_default(self):
        body = {"model": "Qwen3.5-9B-Q4_K_M", "messages": []}
        self.assertTrue(gateway.apply_reasoning_defaults(self.cfg, "v1/chat/completions", body))
        self.assertEqual(body["chat_template_kwargs"], {"enable_thinking": False})

    def test_explicit_client_field_wins(self):
        body = {"model": "Qwen3.5-9B-Q4_K_M",
                "chat_template_kwargs": {"enable_thinking": True}}
        self.assertFalse(gateway.apply_reasoning_defaults(self.cfg, "v1/chat/completions", body))
        self.assertTrue(body["chat_template_kwargs"]["enable_thinking"])

    def test_other_key_in_chat_template_is_kept(self):
        body = {"model": "Qwen3.5-9B-Q4_K_M",
                "chat_template_kwargs": {"top_k": 20}}
        self.assertTrue(gateway.apply_reasoning_defaults(self.cfg, "v1/chat/completions", body))
        self.assertEqual(body["chat_template_kwargs"], {"top_k": 20, "enable_thinking": False})

    def test_reasoning_effort_default(self):
        body = {"model": "Olala-v1.0-mini-7A1B-q5_k_m", "messages": []}
        self.assertTrue(gateway.apply_reasoning_defaults(self.cfg, "v1/chat/completions", body))
        self.assertEqual(body["reasoning_effort"], "disabled")

    def test_explicit_reasoning_effort_wins(self):
        body = {"model": "Olala-v1.0-mini-7A1B-q5_k_m", "reasoning_effort": "high"}
        self.assertFalse(gateway.apply_reasoning_defaults(self.cfg, "v1/chat/completions", body))
        self.assertEqual(body["reasoning_effort"], "high")

    def test_unlisted_model_untouched(self):
        body = {"model": "Qwen3.5-4B-Q6_K", "messages": []}
        self.assertFalse(gateway.apply_reasoning_defaults(self.cfg, "v1/chat/completions", body))
        self.assertNotIn("chat_template_kwargs", body)

    def test_other_endpoint_untouched(self):
        body = {"model": "Qwen3.5-9B-Q4_K_M", "input": "hello"}
        self.assertFalse(gateway.apply_reasoning_defaults(self.cfg, "v1/embeddings", body))
        self.assertNotIn("chat_template_kwargs", body)

    def test_config_loads_effort_defaults(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "config.toml"
            path.write_text(
                '[reasoning_defaults]\n'
                'chat_template_disable = ["m-think"]\n'
                'reasoning_effort_disable = ["m-off"]\n'
                'reasoning_effort_defaults = { '
                '"Muse-Glimmer-1.5-30B" = "low", '
                '"m-medium" = "  medium  ", '
                '"m-empty" = "", '
                '"m-blank" = "   ", '
                '"m-number" = 5 }\n',
                encoding="utf-8",
            )
            cfg = gateway.Config.load(str(path))
        self.assertIsInstance(cfg.reasoning_effort_defaults, dict)
        self.assertEqual(cfg.reasoning_effort_defaults, {
            "Muse-Glimmer-1.5-30B": "low",
            "m-medium": "medium",
        })
        # Retrocompatibilite : les deux listes historiques restent chargees.
        self.assertEqual(cfg.reasoning_chat_template_disable, {"m-think"})
        self.assertEqual(cfg.reasoning_effort_disable, {"m-off"})

    def test_config_ignores_non_table_effort_defaults(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "config.toml"
            path.write_text(
                '[reasoning_defaults]\n'
                'reasoning_effort_defaults = ["low"]\n',
                encoding="utf-8",
            )
            cfg = gateway.Config.load(str(path))
        self.assertEqual(cfg.reasoning_effort_defaults, {})

    def test_effort_default_injected(self):
        self.cfg.reasoning_effort_defaults = {"Muse-Glimmer-1.5-30B": "low"}
        body = {"model": "Muse-Glimmer-1.5-30B", "messages": []}
        self.assertTrue(gateway.apply_reasoning_defaults(
            self.cfg, "v1/chat/completions", body))
        self.assertEqual(body["reasoning_effort"], "low")

    def test_effort_default_preserves_client_value(self):
        self.cfg.reasoning_effort_defaults = {"Muse-Glimmer-1.5-30B": "low"}
        body = {"model": "Muse-Glimmer-1.5-30B", "reasoning_effort": "high"}
        self.assertFalse(gateway.apply_reasoning_defaults(
            self.cfg, "v1/chat/completions", body))
        self.assertEqual(body["reasoning_effort"], "high")

    def test_effort_default_preserves_explicit_none(self):
        self.cfg.reasoning_effort_defaults = {"Muse-Glimmer-1.5-30B": "low"}
        body = {"model": "Muse-Glimmer-1.5-30B", "reasoning_effort": None}
        self.assertFalse(gateway.apply_reasoning_defaults(
            self.cfg, "v1/chat/completions", body))
        self.assertIsNone(body["reasoning_effort"])

    def test_disable_wins_over_effort_default(self):
        # Priorite documentee : reasoning_effort_disable gagne quand un modele
        # est dans les deux, pour rester deterministe et retrocompatible.
        self.cfg.reasoning_effort_defaults = {
            "Olala-v1.0-mini-7A1B-q5_k_m": "low"}
        body = {"model": "Olala-v1.0-mini-7A1B-q5_k_m", "messages": []}
        self.assertTrue(gateway.apply_reasoning_defaults(
            self.cfg, "v1/chat/completions", body))
        self.assertEqual(body["reasoning_effort"], "disabled")

    def test_effort_default_unlisted_model_untouched(self):
        self.cfg.reasoning_effort_defaults = {"Muse-Glimmer-1.5-30B": "low"}
        body = {"model": "Qwen3.5-4B-Q6_K", "messages": []}
        self.assertFalse(gateway.apply_reasoning_defaults(
            self.cfg, "v1/chat/completions", body))
        self.assertNotIn("reasoning_effort", body)

    def test_effort_default_other_endpoint_untouched(self):
        self.cfg.reasoning_effort_defaults = {"Muse-Glimmer-1.5-30B": "low"}
        body = {"model": "Muse-Glimmer-1.5-30B", "input": "hello"}
        self.assertFalse(gateway.apply_reasoning_defaults(
            self.cfg, "v1/embeddings", body))
        self.assertNotIn("reasoning_effort", body)

    def test_effort_default_idempotent(self):
        self.cfg.reasoning_effort_defaults = {"Muse-Glimmer-1.5-30B": "low"}
        body = {"model": "Muse-Glimmer-1.5-30B", "messages": []}
        self.assertTrue(gateway.apply_reasoning_defaults(
            self.cfg, "v1/chat/completions", body))
        self.assertFalse(gateway.apply_reasoning_defaults(
            self.cfg, "v1/chat/completions", body))
        self.assertEqual(body["reasoning_effort"], "low")


if __name__ == "__main__":
    unittest.main()
