"""OpenRouter model and provider contracts for paid four-layer v2 runs."""

from __future__ import annotations

import unittest
from unittest.mock import Mock, patch

from structural_coding.openrouter_client import (
    OpenRouterClient,
    ProviderPolicyViolation,
)
from structural_coding.v2.catalog import instrument_manifest
from structural_coding.v2.run_all import main as run_all_main
from structural_coding.v2.run_stage1 import (
    DEFAULT_EXTRACTOR_MODEL,
    REQUIRED_PROVIDER_SLUG,
    _build_parser,
    provider_policy,
)


class V2ProviderRoutingTests(unittest.TestCase):
    def test_frozen_instrument_defaults_to_terra_and_openai_only(self) -> None:
        args = _build_parser().parse_args([])
        self.assertEqual(instrument_manifest("core_v2")["status"], "frozen")
        self.assertEqual(args.model, "openai/gpt-5.6-terra")
        self.assertEqual(args.model, DEFAULT_EXTRACTOR_MODEL)

        policy = provider_policy(args)
        self.assertEqual(policy["only"], [REQUIRED_PROVIDER_SLUG])
        self.assertEqual(policy["order"], [REQUIRED_PROVIDER_SLUG])
        self.assertFalse(policy["allow_fallbacks"])
        with self.assertRaises(SystemExit):
            _build_parser().parse_args(["--model", "openai/gpt-5.6-sol"])

    def test_strict_schema_keeps_provider_policy(self) -> None:
        policy = {
            "only": ["openai"],
            "order": ["openai"],
            "allow_fallbacks": False,
        }
        client = OpenRouterClient(
            model="openai/gpt-5.6-terra",
            api_key="test-key",
            base_url="https://example.invalid/api/v1",
            extra_params={"provider": policy},
        )
        try:
            payload = client._build_payload(
                [{"role": "user", "content": "test"}],
                {
                    "type": "object",
                    "properties": {},
                    "additionalProperties": False,
                },
                "test_schema",
                0.0,
                32,
                True,
            )
            fallback_payload = client._build_payload(
                [{"role": "user", "content": "test"}],
                {
                    "type": "object",
                    "properties": {},
                    "additionalProperties": False,
                },
                "test_schema",
                0.0,
                32,
                False,
            )
        finally:
            client.close()

        self.assertEqual(payload["model"], "openai/gpt-5.6-terra")
        self.assertEqual(payload["provider"]["only"], ["openai"])
        self.assertEqual(payload["provider"]["order"], ["openai"])
        self.assertFalse(payload["provider"]["allow_fallbacks"])
        self.assertTrue(payload["provider"]["require_parameters"])
        self.assertEqual(fallback_payload["provider"]["only"], ["openai"])
        self.assertEqual(fallback_payload["provider"]["order"], ["openai"])
        self.assertFalse(fallback_payload["provider"]["allow_fallbacks"])

    def test_provider_sorting_cannot_widen_the_openai_only_route(self) -> None:
        args = _build_parser().parse_args(["--route", "throughput"])
        with self.assertRaises(ValueError):
            provider_policy(args)

    def test_run_all_passes_online_budget_and_dev_scope_to_stage1(self) -> None:
        with patch(
            "structural_coding.v2.run_all.stage1_main",
            return_value=0,
        ) as stage1, patch(
            "structural_coding.v2.run_all.stage2_main",
            return_value=0,
        ):
            self.assertEqual(
                run_all_main(
                    [
                        "--dev",
                        "--limit",
                        "2",
                        "--budget-usd",
                        "0.5",
                        "--max-retries",
                        "2",
                        "--tag",
                        "api-pilot",
                    ]
                ),
                0,
            )
        stage1_args = stage1.call_args.args[0]
        self.assertIn("--dev", stage1_args)
        self.assertEqual(
            stage1_args[stage1_args.index("--budget-usd") + 1],
            "0.5",
        )
        self.assertEqual(
            stage1_args[stage1_args.index("--max-retries") + 1],
            "2",
        )

    def test_openai_display_name_is_accepted(self) -> None:
        client = OpenRouterClient(
            model="openai/gpt-5.6-terra",
            api_key="test-key",
            base_url="https://example.invalid/api/v1",
            max_retries=1,
            extra_params={
                "provider": {
                    "only": ["openai"],
                    "allow_fallbacks": False,
                }
            },
        )
        response = Mock()
        response.status_code = 200
        response.json.return_value = {
            "provider": "OpenAI",
            "usage": {"prompt_tokens": 1, "completion_tokens": 1, "cost": 0.01},
            "choices": [{"message": {"content": '{"answers":[]}'}}],
        }
        client._client.close()
        client._client = Mock()
        client._client.post.return_value = response

        result = client.chat_json(
            [{"role": "user", "content": "test"}],
            require_keys=("answers",),
        )
        self.assertEqual(result, {"answers": []})
        self.assertEqual(client.last_provider(), "OpenAI")

    def test_response_from_non_openai_provider_is_rejected(self) -> None:
        for served_by in ("Azure", "Amazon Bedrock", None):
            with self.subTest(served_by=served_by):
                client = OpenRouterClient(
                    model="openai/gpt-5.6-terra",
                    api_key="test-key",
                    base_url="https://example.invalid/api/v1",
                    max_retries=1,
                    extra_params={
                        "provider": {
                            "only": ["openai"],
                            "allow_fallbacks": False,
                        }
                    },
                )
                response = Mock()
                response.status_code = 200
                response.json.return_value = {
                    "provider": served_by,
                    "usage": {
                        "prompt_tokens": 1,
                        "completion_tokens": 1,
                        "cost": 0.01,
                    },
                    "choices": [{"message": {"content": '{"answers":[]}'}}],
                }
                client._client.close()
                client._client = Mock()
                client._client.post.return_value = response

                with self.assertRaises(ProviderPolicyViolation):
                    client.chat_json([{"role": "user", "content": "test"}])


if __name__ == "__main__":
    unittest.main()
