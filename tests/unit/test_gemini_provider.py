"""Unit tests for the Gemini adapter; no network or API key is used."""
import json
import os
import sys
import unittest
from unittest.mock import MagicMock, patch

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))

from config import AppConfig
from models.exceptions import LLMAuthenticationError, LLMProviderError, LLMRateLimitError
from models.llm_request import LLMRequest
from models.llm_response import LLMResponse, TokenUsage
from services.providers import gemini_provider
from services.providers.gemini_provider import GeminiProvider


def _config(**overrides) -> AppConfig:
    defaults = {
        "gemini_api_key": "unit-test-key",
        "gemini_model": "gemini-test",
        "llm_retries": 2,
        "llm_timeout_seconds": 12,
    }
    defaults.update(overrides)
    return AppConfig(**defaults)


def _fake_genai(response_text: str = '{"summary": "ok"}'):
    fake = MagicMock()
    response = MagicMock()
    response.text = response_text
    response.usage_metadata.prompt_token_count = 11
    response.usage_metadata.candidates_token_count = 7
    response.usage_metadata.total_token_count = 18
    fake.Client.return_value.models.generate_content.return_value = response
    return fake


class TestGeminiProvider(unittest.TestCase):

    def test_missing_api_key_is_an_authentication_error(self):
        with self.assertRaises(LLMAuthenticationError):
            GeminiProvider(AppConfig(gemini_api_key=""))

    @patch.object(gemini_provider, "genai", None)
    def test_missing_sdk_is_a_provider_error(self):
        with self.assertRaises(LLMProviderError):
            GeminiProvider(_config())

    def test_generate_configures_json_output_and_parses_usage(self):
        fake = _fake_genai()
        fake_types = MagicMock()
        with patch.object(gemini_provider, "genai", fake), patch.object(gemini_provider, "types", fake_types):
            provider = GeminiProvider(_config())
            response = provider.generate(LLMRequest(prompt="Summarize this."))

        self.assertEqual(response.parsed, {"summary": "ok"})
        self.assertEqual(response.usage, TokenUsage(11, 7, 18))
        fake_types.HttpOptions.assert_called_once_with(timeout=12000)
        fake.Client.assert_called_once_with(
            api_key="unit-test-key",
            http_options=fake_types.HttpOptions.return_value,
        )
        fake_types.GenerateContentConfig.assert_called_once_with(
            system_instruction=None,
            temperature=0.2,
            max_output_tokens=4096,
            response_mime_type="application/json",
        )

    def test_rate_limit_is_retried(self):
        fake = _fake_genai()
        success = LLMResponse("{}", "gemini-test", TokenUsage(), 1.0, parsed={})
        fake_types = MagicMock()
        with patch.object(gemini_provider, "genai", fake), patch.object(gemini_provider, "types", fake_types):
            provider = GeminiProvider(_config())
            with patch.object(
                provider,
                "_call",
                side_effect=[LLMRateLimitError("quota"), success],
            ) as call, patch.object(gemini_provider.time, "sleep") as sleep:
                response = provider.generate(LLMRequest(prompt="Retry."))

        self.assertIs(response, success)
        self.assertEqual(call.call_count, 2)
        sleep.assert_called_once_with(2)

    def test_api_error_is_mapped_to_a_domain_exception(self):
        fake = _fake_genai()
        fake.Client.return_value.models.generate_content.side_effect = Exception("403 invalid API key")
        fake_types = MagicMock()
        with patch.object(gemini_provider, "genai", fake), patch.object(gemini_provider, "types", fake_types):
            provider = GeminiProvider(_config())
            with self.assertRaises(LLMAuthenticationError):
                provider.generate(LLMRequest(prompt="Authenticate."))


if __name__ == "__main__":
    unittest.main(verbosity=2)
