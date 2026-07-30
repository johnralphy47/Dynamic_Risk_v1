"""
LEVEL 1 — UNIT TESTS  (Phase 7)
Scope : Every domain model, LLMService, and ResearchAnalysisService in isolation.
        Zero real I/O. All providers mocked.
"""
import os
import sys
import unittest
from datetime import datetime, timezone
from unittest.mock import MagicMock, patch

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))

from config import AppConfig
from models.citation import Citation
from models.confidence_score import ConfidenceScore
from models.document import Document, DocumentMetadata, DocumentType
from models.exceptions import (
    LLMAuthenticationError, LLMProviderError, LLMRateLimitError,
    LLMResponseParseError, LLMTimeoutError,
)
from models.llm_request import LLMRequest
from models.llm_response import LLMResponse, TokenUsage
from models.research_finding import ResearchFinding
from services.llm_service import LLMService
from services.providers.llm_provider import BaseLLMProvider

CONFIG = AppConfig()


def _make_provider(content='{"summary":"s","key_points":[],"citations":[],"confidence":{"score":0.8,"rationale":"r"}}',
                   parsed=None):
    provider = MagicMock(spec=BaseLLMProvider)
    provider.generate.return_value = LLMResponse(
        content=content,
        model="gemini-2.0-flash",
        usage=TokenUsage(prompt_tokens=100, completion_tokens=50, total_tokens=150),
        latency_ms=250.0,
        parsed=parsed or __import__("json").loads(content),
        request_id="test-req-id",
    )
    return provider


def _make_doc(tmpdir: str, ticker: str = "TSLA") -> Document:
    import tempfile
    path = os.path.join(tmpdir, f"{ticker}.htm")
    with open(path, "w") as f:
        f.write("<html><body><h1>Item 1A. Risk Factors</h1><p>Competition is intense.</p></body></html>")
    return Document(metadata=DocumentMetadata(
        ticker=ticker, cik="1318605", accession_number="0001318605-23-000010",
        document_type=DocumentType.FILING_10K, source_url="https://sec.gov/test",
        downloaded_at=datetime.now(timezone.utc), file_path=path, file_size_bytes=100,
    ))


# ── LLMRequest ────────────────────────────────────────────────────────────────

class TestLLMRequest(unittest.TestCase):

    def test_is_frozen(self):
        req = LLMRequest(prompt="test")
        with self.assertRaises(Exception):
            req.prompt = "other"  # type: ignore

    def test_defaults(self):
        req = LLMRequest(prompt="hello")
        self.assertEqual(req.temperature, 0.2)
        self.assertEqual(req.max_tokens, 4096)
        self.assertEqual(req.response_format, "json")
        self.assertEqual(req.system_prompt, "")

    def test_custom_values_stored(self):
        req = LLMRequest(prompt="p", model="gemini-pro", temperature=0.7, max_tokens=1000)
        self.assertEqual(req.model, "gemini-pro")
        self.assertEqual(req.temperature, 0.7)
        self.assertEqual(req.max_tokens, 1000)


# ── LLMResponse / TokenUsage ──────────────────────────────────────────────────

class TestLLMResponse(unittest.TestCase):

    def test_is_frozen(self):
        r = LLMResponse(content="x", model="m", usage=TokenUsage(), latency_ms=1.0)
        with self.assertRaises(Exception):
            r.content = "y"  # type: ignore

    def test_token_usage_defaults_zero(self):
        u = TokenUsage()
        self.assertEqual(u.total_tokens, 0)

    def test_token_usage_stores_values(self):
        u = TokenUsage(prompt_tokens=10, completion_tokens=20, total_tokens=30)
        self.assertEqual(u.total_tokens, 30)

    def test_parsed_defaults_none(self):
        r = LLMResponse(content="x", model="m", usage=TokenUsage(), latency_ms=1.0)
        self.assertIsNone(r.parsed)


# ── ConfidenceScore ───────────────────────────────────────────────────────────

class TestConfidenceScore(unittest.TestCase):

    def test_high_label_at_0_8(self):
        self.assertEqual(ConfidenceScore(0.8, "r").label, "HIGH")

    def test_medium_label_at_0_5(self):
        self.assertEqual(ConfidenceScore(0.5, "r").label, "MEDIUM")

    def test_low_label_at_0_3(self):
        self.assertEqual(ConfidenceScore(0.3, "r").label, "LOW")

    def test_boundary_1_0_is_high(self):
        self.assertEqual(ConfidenceScore(1.0, "r").label, "HIGH")

    def test_boundary_0_0_is_low(self):
        self.assertEqual(ConfidenceScore(0.0, "r").label, "LOW")

    def test_invalid_score_raises(self):
        with self.assertRaises(ValueError):
            ConfidenceScore(1.1, "r")

    def test_negative_score_raises(self):
        with self.assertRaises(ValueError):
            ConfidenceScore(-0.1, "r")

    def test_is_frozen(self):
        c = ConfidenceScore(0.9, "r")
        with self.assertRaises(Exception):
            c.score = 0.1  # type: ignore


# ── Citation ──────────────────────────────────────────────────────────────────

class TestCitation(unittest.TestCase):

    def _make(self):
        return Citation(
            accession_number="0001318605-23-000010",
            document_type=DocumentType.FILING_10K,
            section="Risk Factors",
            chunk_index=2,
            excerpt="Competition is intense globally.",
        )

    def test_is_frozen(self):
        c = self._make()
        with self.assertRaises(Exception):
            c.section = "MD&A"  # type: ignore

    def test_fields_stored(self):
        c = self._make()
        self.assertEqual(c.section, "Risk Factors")
        self.assertEqual(c.document_type, DocumentType.FILING_10K)
        self.assertEqual(c.chunk_index, 2)


# ── ResearchFinding ───────────────────────────────────────────────────────────

class TestResearchFinding(unittest.TestCase):

    def _make(self, score=0.9):
        return ResearchFinding(
            ticker="TSLA",
            query="risk factors",
            summary="Tesla faces competition.",
            key_points=["Point 1", "Point 2"],
            citations=[],
            confidence=ConfidenceScore(score, "clear evidence"),
            raw_llm_response="{}",
        )

    def test_is_frozen(self):
        f = self._make()
        with self.assertRaises(Exception):
            f.ticker = "AAPL"  # type: ignore

    def test_is_high_confidence_true(self):
        self.assertTrue(self._make(0.9).is_high_confidence)

    def test_is_high_confidence_false(self):
        self.assertFalse(self._make(0.5).is_high_confidence)

    def test_fields_stored(self):
        f = self._make()
        self.assertEqual(f.ticker, "TSLA")
        self.assertEqual(len(f.key_points), 2)


# ── LLMService ────────────────────────────────────────────────────────────────

class TestLLMService(unittest.TestCase):

    def test_complete_returns_llm_response(self):
        svc = LLMService(_make_provider(), CONFIG)
        result = svc.complete("What are the risks?")
        self.assertIsInstance(result, LLMResponse)

    def test_complete_passes_prompt_to_provider(self):
        provider = _make_provider()
        LLMService(provider, CONFIG).complete("test prompt")
        call_args = provider.generate.call_args[0][0]
        self.assertEqual(call_args.prompt, "test prompt")

    def test_complete_passes_system_prompt(self):
        provider = _make_provider()
        LLMService(provider, CONFIG).complete("p", system_prompt="sys")
        self.assertEqual(provider.generate.call_args[0][0].system_prompt, "sys")

    def test_complete_uses_config_model(self):
        provider = _make_provider()
        LLMService(provider, CONFIG).complete("p")
        self.assertEqual(provider.generate.call_args[0][0].model, CONFIG.gemini_model)

    def test_complete_json_returns_parsed_dict(self):
        svc = LLMService(_make_provider(), CONFIG)
        result = svc.complete_json("What are the risks?")
        self.assertIsInstance(result, dict)

    def test_complete_json_raises_on_unparseable_response(self):
        provider = MagicMock(spec=BaseLLMProvider)
        provider.generate.return_value = LLMResponse(
            content="not json at all",
            model="m", usage=TokenUsage(), latency_ms=1.0, parsed=None,
        )
        with self.assertRaises(LLMResponseParseError):
            LLMService(provider, CONFIG).complete_json("p")

    def test_complete_empty_prompt_raises(self):
        with self.assertRaises(ValueError):
            LLMService(_make_provider(), CONFIG).complete("")

    def test_complete_whitespace_prompt_raises(self):
        with self.assertRaises(ValueError):
            LLMService(_make_provider(), CONFIG).complete("   ")

    def test_complete_assigns_request_id(self):
        provider = _make_provider()
        LLMService(provider, CONFIG).complete("p")
        req = provider.generate.call_args[0][0]
        self.assertIsNotNone(req.request_id)

    def test_complete_custom_temperature(self):
        provider = _make_provider()
        LLMService(provider, CONFIG).complete("p", temperature=0.9)
        self.assertEqual(provider.generate.call_args[0][0].temperature, 0.9)


# ── LLM Exception hierarchy ───────────────────────────────────────────────────

class TestLLMExceptions(unittest.TestCase):

    def test_all_llm_errors_inherit_from_llm_error(self):
        from models.exceptions import LLMError
        for cls in (LLMAuthenticationError, LLMRateLimitError,
                    LLMTimeoutError, LLMResponseParseError, LLMProviderError):
            self.assertTrue(issubclass(cls, LLMError))

    def test_llm_error_inherits_from_dynamic_risk_error(self):
        from models.exceptions import LLMError, DynamicRiskError
        self.assertTrue(issubclass(LLMError, DynamicRiskError))


# ── AppConfig LLM fields ──────────────────────────────────────────────────────

class TestAppConfigLLMFields(unittest.TestCase):

    def test_gemini_model_has_default(self):
        self.assertIsInstance(CONFIG.gemini_model, str)
        self.assertGreater(len(CONFIG.gemini_model), 0)

    def test_llm_retries_positive(self):
        self.assertGreater(CONFIG.llm_retries, 0)

    def test_llm_temperature_in_range(self):
        self.assertGreaterEqual(CONFIG.llm_temperature, 0.0)
        self.assertLessEqual(CONFIG.llm_temperature, 1.0)

    def test_llm_max_tokens_positive(self):
        self.assertGreater(CONFIG.llm_max_tokens, 0)

    def test_llm_timeout_positive(self):
        self.assertGreater(CONFIG.llm_timeout_seconds, 0)


if __name__ == "__main__":
    unittest.main(verbosity=2)
