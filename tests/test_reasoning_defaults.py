#!/usr/bin/env python3
"""Unit tests for the per-model reasoning defaults injected by the gateway."""
import unittest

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


if __name__ == "__main__":
    unittest.main()
