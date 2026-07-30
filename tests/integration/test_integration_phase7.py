"""
LEVEL 2 — INTEGRATION TESTS  (Phase 7)
Scope : LLMService + ResearchAnalysisService wired together.
        RAG pipeline is real (temp filesystem). LLM provider is mocked.
"""
import json
import os
import sys
import tempfile
import unittest
from datetime import datetime, timezone
from unittest.mock import MagicMock, patch

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))

from config import AppConfig
from models.citation import Citation
from models.confidence_score import ConfidenceScore
from models.document import Document, DocumentMetadata, DocumentType
from models.llm_response import LLMResponse, TokenUsage
from models.research_finding import ResearchFinding
from services.llm_service import LLMService
from services.providers.embedding_provider import EmbeddingProvider
from services.providers.llm_provider import BaseLLMProvider
from services.providers.vector_store_provider import InMemoryVectorStoreProvider
from services.rag_service import RAGService
from services.research_analysis_service import ResearchAnalysisService

CONFIG = AppConfig()

_VALID_JSON = json.dumps({
    "summary": "Tesla faces intense competition and supply chain risks.",
    "key_points": [
        "Market Risk — EV competition from legacy OEMs intensifying",
        "Operational Risk — semiconductor shortages impacting production",
        "Financial — revenue grew 51% YoY to $81.5B",
    ],
    "citations": [
        {
            "accession_number": "0001318605-23-000010",
            "section": "Risk Factors",
            "excerpt": "We face intense competition from legacy automakers.",
        }
    ],
    "confidence": {"score": 0.85, "rationale": "Strong evidence from Item 1A."},
})

_SEC_HTML = """
<html><body>
<h1>Item 1A. Risk Factors</h1>
<p>We face intense competition from legacy automakers and new EV entrants globally.</p>
<h2>Item 7. Management Discussion and Analysis</h2>
<p>Revenue increased 51 percent year-over-year to 81.5 billion dollars.</p>
</body></html>
"""


def _mock_llm_provider(response_json: str = _VALID_JSON) -> BaseLLMProvider:
    provider = MagicMock(spec=BaseLLMProvider)
    provider.generate.return_value = LLMResponse(
        content=response_json,
        model="gemini-2.0-flash",
        usage=TokenUsage(100, 50, 150),
        latency_ms=300.0,
        parsed=json.loads(response_json),
        request_id="test-id",
    )
    return provider


def _mock_embedding_provider(dim: int = 8) -> EmbeddingProvider:
    provider = MagicMock(spec=EmbeddingProvider)
    counter = [0]
    def _embed(texts):
        out = []
        for _ in texts:
            v = [(counter[0] * 0.01 + i * 0.1) % 1.0 for i in range(dim)]
            counter[0] += 1
            out.append(v)
        return out
    provider.embed.side_effect = _embed
    return provider


def _make_doc(tmpdir: str, ticker: str = "TSLA") -> Document:
    path = os.path.join(tmpdir, f"{ticker}.htm")
    with open(path, "w", encoding="utf-8") as f:
        f.write(_SEC_HTML)
    return Document(metadata=DocumentMetadata(
        ticker=ticker, cik="1318605", accession_number="0001318605-23-000010",
        document_type=DocumentType.FILING_10K, source_url="https://sec.gov/test",
        downloaded_at=datetime.now(timezone.utc), file_path=path, file_size_bytes=len(_SEC_HTML),
    ))


# ── LLMService + provider integration ────────────────────────────────────────

class TestLLMServiceProviderIntegration(unittest.TestCase):

    def setUp(self):
        self.provider = _mock_llm_provider()
        self.svc = LLMService(self.provider, CONFIG)

    def test_complete_returns_response_with_content(self):
        r = self.svc.complete("What are the risks?")
        self.assertIsInstance(r.content, str)
        self.assertGreater(len(r.content), 0)

    def test_complete_json_returns_dict(self):
        result = self.svc.complete_json("What are the risks?")
        self.assertIsInstance(result, dict)

    def test_complete_json_has_expected_keys(self):
        result = self.svc.complete_json("What are the risks?")
        self.assertIn("summary", result)
        self.assertIn("key_points", result)
        self.assertIn("citations", result)
        self.assertIn("confidence", result)

    def test_provider_called_once_per_complete(self):
        self.svc.complete("p1")
        self.svc.complete("p2")
        self.assertEqual(self.provider.generate.call_count, 2)

    def test_system_prompt_forwarded_to_provider(self):
        self.svc.complete("p", system_prompt="You are an analyst.")
        req = self.provider.generate.call_args[0][0]
        self.assertEqual(req.system_prompt, "You are an analyst.")


# ── ResearchAnalysisService integration ──────────────────────────────────────

class TestResearchAnalysisServiceIntegration(unittest.TestCase):

    def setUp(self):
        self.tmpdir = tempfile.mkdtemp()
        self.doc = _make_doc(self.tmpdir)
        embed_provider = _mock_embedding_provider()
        store = InMemoryVectorStoreProvider()
        rag = RAGService(CONFIG, embed_provider, store)
        llm_svc = LLMService(_mock_llm_provider(), CONFIG)
        self.service = ResearchAnalysisService(llm_service=llm_svc, rag_service=rag, config=CONFIG)

    def test_analyze_returns_list(self):
        result = self.service.analyze([self.doc], "TSLA")
        self.assertIsInstance(result, list)

    def test_analyze_returns_research_findings(self):
        result = self.service.analyze([self.doc], "TSLA")
        for f in result:
            self.assertIsInstance(f, ResearchFinding)

    def test_findings_have_correct_ticker(self):
        result = self.service.analyze([self.doc], "TSLA")
        self.assertTrue(all(f.ticker == "TSLA" for f in result))

    def test_findings_have_non_empty_summary(self):
        result = self.service.analyze([self.doc], "TSLA")
        self.assertTrue(all(len(f.summary) > 0 for f in result))

    def test_findings_have_confidence_scores(self):
        result = self.service.analyze([self.doc], "TSLA")
        for f in result:
            self.assertIsInstance(f.confidence, ConfidenceScore)
            self.assertGreaterEqual(f.confidence.score, 0.0)
            self.assertLessEqual(f.confidence.score, 1.0)

    def test_findings_have_citations(self):
        result = self.service.analyze([self.doc], "TSLA")
        for f in result:
            self.assertIsInstance(f.citations, list)

    def test_citations_are_citation_instances(self):
        result = self.service.analyze([self.doc], "TSLA")
        for f in result:
            for c in f.citations:
                self.assertIsInstance(c, Citation)

    def test_wrong_ticker_returns_empty(self):
        result = self.service.analyze([self.doc], "AAPL")
        self.assertEqual(result, [])

    def test_empty_documents_returns_empty(self):
        embed_provider = _mock_embedding_provider()
        store = InMemoryVectorStoreProvider()
        rag = RAGService(CONFIG, embed_provider, store)
        svc = ResearchAnalysisService(LLMService(_mock_llm_provider(), CONFIG), rag, CONFIG)
        result = svc.analyze([], "TSLA")
        self.assertEqual(result, [])


# ── LLM parse error graceful handling ────────────────────────────────────────

class TestResearchAnalysisServiceParseErrorHandling(unittest.TestCase):

    def setUp(self):
        self.tmpdir = tempfile.mkdtemp()
        self.doc = _make_doc(self.tmpdir)

    def _make_service(self, response_json: str) -> ResearchAnalysisService:
        embed_provider = _mock_embedding_provider()
        store = InMemoryVectorStoreProvider()
        rag = RAGService(CONFIG, embed_provider, store)
        provider = MagicMock(spec=BaseLLMProvider)
        provider.generate.return_value = LLMResponse(
            content=response_json, model="m",
            usage=TokenUsage(), latency_ms=1.0, parsed=None,
        )
        return ResearchAnalysisService(LLMService(provider, CONFIG), rag, CONFIG)

    def test_invalid_json_response_skipped_gracefully(self):
        svc = self._make_service("not valid json at all")
        result = svc.analyze([self.doc], "TSLA")
        # Should return empty list (all findings skipped) rather than raising
        self.assertIsInstance(result, list)

    def test_no_exception_raised_on_bad_llm_response(self):
        svc = self._make_service("not valid json at all")
        try:
            svc.analyze([self.doc], "TSLA")
        except Exception as exc:
            self.fail(f"analyze() raised unexpectedly: {exc}")


if __name__ == "__main__":
    unittest.main(verbosity=2)
