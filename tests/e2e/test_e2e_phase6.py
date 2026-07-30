"""
LEVEL 3 — END-TO-END TESTS  (Phase 6)
Scope : Full RAG pipeline from HTML file on disk → parse → clean → chunk →
        embed → index → retrieve → ResearchContext.
        EmbeddingProvider is mocked (deterministic vectors, no model download).
        All other components are real — no other mocks.
Gate  : Always runs (no network required).
"""
import os
import sys
import tempfile
import unittest
from datetime import datetime, timezone
from unittest.mock import MagicMock

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))

from config import AppConfig
from models.document import Document, DocumentMetadata, DocumentType
from models.document_chunk import DocumentChunk
from models.research_context import ResearchContext
from services.providers.embedding_provider import EmbeddingProvider
from services.providers.vector_store_provider import InMemoryVectorStoreProvider
from services.rag_service import RAGService

CONFIG = AppConfig()

_SEC_HTML = """
<html><body>
<script>remove this js</script>
<style>.x { color: red }</style>
<nav>Navigation menu</nav>
<h1>Item 1. Business</h1>
<p>Tesla, Inc. designs, develops, manufactures, leases, and sells electric vehicles,
energy generation and storage systems, and related services. The company operates
through two segments: Automotive, and Energy Generation and Storage.</p>

<h2>Item 1A. Risk Factors</h2>
<p>We face intense competition in the automotive industry from both established
legacy automakers and new electric vehicle entrants. Our ability to grow depends
on consumer adoption of electric vehicles and the availability of charging infrastructure.</p>
<p>Supply chain disruptions, including shortages of semiconductors and battery materials,
could materially impact our production volumes and financial results.</p>

<h2>Item 7. Management Discussion and Analysis</h2>
<p>Total revenues increased 51 percent year-over-year to 81.5 billion dollars,
driven by record vehicle deliveries of 1.31 million units. Automotive gross margin
was 25.6 percent, reflecting manufacturing efficiencies at our Gigafactories.</p>
<p>Operating income reached 13.7 billion dollars, representing an operating margin
of 16.8 percent, the highest in our history as a public company.</p>

<h2>Item 8. Financial Statements</h2>
<p>Cash and cash equivalents totaled 22.2 billion dollars at year end.
Total debt outstanding was 1.6 billion dollars. Free cash flow was 7.6 billion dollars.</p>

<footer>Page footer content</footer>
</body></html>
"""


def _mock_embedding_provider(dim: int = 16) -> EmbeddingProvider:
    """Deterministic mock: each call returns unique incrementing vectors."""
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
    path = os.path.join(tmpdir, f"{ticker}_10k.htm")
    with open(path, "w", encoding="utf-8") as f:
        f.write(_SEC_HTML)
    return Document(metadata=DocumentMetadata(
        ticker=ticker,
        cik="1318605",
        accession_number="0001318605-23-000010",
        document_type=DocumentType.FILING_10K,
        source_url="https://www.sec.gov/Archives/edgar/data/1318605/000131860523000010/tsla-20221231.htm",
        downloaded_at=datetime.now(timezone.utc),
        file_path=path,
        file_size_bytes=len(_SEC_HTML),
    ))


# ── Full pipeline: index then query ───────────────────────────────────────────

class TestE2ERAGPipelineIndexAndQuery(unittest.TestCase):

    def setUp(self):
        self.tmpdir = tempfile.mkdtemp()
        self.provider = _mock_embedding_provider()
        self.store = InMemoryVectorStoreProvider()
        self.rag = RAGService(CONFIG, self.provider, self.store)
        self.doc = _make_doc(self.tmpdir)
        self.indexed = self.rag.index([self.doc])

    def test_index_produces_chunks(self):
        self.assertGreater(self.indexed, 0)

    def test_query_returns_research_context(self):
        ctx = self.rag.query("revenue growth", "TSLA")
        self.assertIsInstance(ctx, ResearchContext)

    def test_query_ticker_is_uppercased(self):
        ctx = self.rag.query("revenue growth", "tsla")
        self.assertEqual(ctx.ticker, "TSLA")

    def test_query_preserves_query_string(self):
        ctx = self.rag.query("risk factors", "TSLA")
        self.assertEqual(ctx.query, "risk factors")

    def test_query_returns_document_chunks(self):
        ctx = self.rag.query("revenue growth", "TSLA")
        for chunk in ctx.chunks:
            self.assertIsInstance(chunk, DocumentChunk)

    def test_query_chunks_belong_to_correct_ticker(self):
        ctx = self.rag.query("revenue growth", "TSLA")
        self.assertTrue(all(c.metadata.ticker == "TSLA" for c in ctx.chunks))

    def test_query_combined_text_is_non_empty(self):
        ctx = self.rag.query("revenue growth", "TSLA")
        self.assertGreater(len(ctx.combined_text), 0)

    def test_query_chunks_count_respects_top_k(self):
        ctx = self.rag.query("revenue growth", "TSLA")
        self.assertLessEqual(len(ctx.chunks), CONFIG.top_k_results)

    def test_noise_tags_not_in_any_chunk(self):
        ctx = self.rag.query("revenue growth", "TSLA")
        combined = ctx.combined_text.lower()
        self.assertNotIn("remove this js", combined)
        self.assertNotIn("color: red", combined)
        self.assertNotIn("navigation menu", combined)
        self.assertNotIn("page footer", combined)

    def test_financial_content_present_in_indexed_store(self):
        all_text = " ".join(c.text for c in self.store._chunks)
        self.assertIn("Tesla", all_text)

    def test_chunks_have_section_labels(self):
        sections = {c.metadata.section for c in self.store._chunks}
        self.assertGreater(len(sections), 0)
        self.assertTrue(all(isinstance(s, str) for s in sections))

    def test_chunks_have_sequential_indices(self):
        indices = [c.metadata.chunk_index for c in self.store._chunks]
        self.assertEqual(sorted(indices), list(range(len(indices))))

    def test_all_chunks_have_embeddings(self):
        for chunk in self.store._chunks:
            self.assertIsNotNone(chunk.embedding)
            self.assertGreater(len(chunk.embedding), 0)

    def test_wrong_ticker_returns_empty_chunks(self):
        ctx = self.rag.query("revenue growth", "AAPL")
        self.assertEqual(ctx.chunks, [])

    def test_wrong_ticker_combined_text_is_empty(self):
        ctx = self.rag.query("revenue growth", "AAPL")
        self.assertEqual(ctx.combined_text, "")


# ── Multiple documents from different tickers ─────────────────────────────────

class TestE2EMultiTickerIsolation(unittest.TestCase):

    def setUp(self):
        self.tmpdir = tempfile.mkdtemp()
        self.provider = _mock_embedding_provider()
        self.store = InMemoryVectorStoreProvider()
        self.rag = RAGService(CONFIG, self.provider, self.store)
        self.tsla_doc = _make_doc(self.tmpdir, "TSLA")
        self.aapl_doc = _make_doc(self.tmpdir, "AAPL")
        self.rag.index([self.tsla_doc, self.aapl_doc])

    def test_tsla_query_returns_only_tsla_chunks(self):
        ctx = self.rag.query("revenue growth", "TSLA")
        self.assertTrue(all(c.metadata.ticker == "TSLA" for c in ctx.chunks))

    def test_aapl_query_returns_only_aapl_chunks(self):
        ctx = self.rag.query("revenue growth", "AAPL")
        self.assertTrue(all(c.metadata.ticker == "AAPL" for c in ctx.chunks))

    def test_total_store_count_is_sum_of_both_docs(self):
        # Both docs have same HTML so chunk counts should be equal
        tsla_chunks = sum(1 for c in self.store._chunks if c.metadata.ticker == "TSLA")
        aapl_chunks = sum(1 for c in self.store._chunks if c.metadata.ticker == "AAPL")
        self.assertEqual(tsla_chunks, aapl_chunks)
        self.assertEqual(self.store.count, tsla_chunks + aapl_chunks)

    def test_unknown_ticker_returns_empty(self):
        ctx = self.rag.query("revenue growth", "MSFT")
        self.assertEqual(ctx.chunks, [])


# ── Multiple queries on same indexed corpus ───────────────────────────────────

class TestE2EMultipleQueries(unittest.TestCase):

    def setUp(self):
        self.tmpdir = tempfile.mkdtemp()
        self.provider = _mock_embedding_provider()
        self.store = InMemoryVectorStoreProvider()
        self.rag = RAGService(CONFIG, self.provider, self.store)
        self.rag.index([_make_doc(self.tmpdir)])

    def test_all_five_research_queries_return_context(self):
        queries = [
            "revenue growth and financial performance",
            "risk factors and material risks",
            "debt obligations and liquidity",
            "management discussion and analysis",
            "legal proceedings and contingencies",
        ]
        for q in queries:
            ctx = self.rag.query(q, "TSLA")
            self.assertIsInstance(ctx, ResearchContext, f"Failed for query: {q}")

    def test_store_count_unchanged_after_multiple_queries(self):
        count_before = self.store.count
        for _ in range(5):
            self.rag.query("revenue growth", "TSLA")
        self.assertEqual(self.store.count, count_before)

    def test_each_query_returns_independent_context(self):
        ctx1 = self.rag.query("revenue growth", "TSLA")
        ctx2 = self.rag.query("risk factors", "TSLA")
        self.assertEqual(ctx1.query, "revenue growth")
        self.assertEqual(ctx2.query, "risk factors")


# ── research_agent wiring ─────────────────────────────────────────────────────

class TestE2EResearchAgentWiring(unittest.TestCase):
    """
    Validates research_agent() correctly consumes documents from state
    and populates research_result using the RAG pipeline.
    """

    def setUp(self):
        self.tmpdir = tempfile.mkdtemp()
        self.doc = _make_doc(self.tmpdir)

    def _run_agent(self, provider: EmbeddingProvider) -> dict:
        from agents.research_agent import research_agent
        from models.company import Company

        company = Company(
            company_name="Tesla, Inc.", ticker="TSLA", cik="1318605",
            exchange="NASDAQ", sector="Consumer Cyclical",
            industry="Auto Manufacturers", country="United States",
        )
        store = InMemoryVectorStoreProvider()
        rag = RAGService(CONFIG, provider, store)

        # Patch RAGService inside research_agent to inject our mock provider
        import unittest.mock as mock
        with mock.patch("agents.research_agent.RAGService", return_value=rag):
            return research_agent({
                "documents": [self.doc],
                "raw_data": {"company": company},
            })

    def test_agent_returns_research_result_key(self):
        result = self._run_agent(_mock_embedding_provider())
        self.assertIn("research_result", result)

    def test_agent_research_result_has_ticker(self):
        result = self._run_agent(_mock_embedding_provider())
        self.assertEqual(result["research_result"]["ticker"], "TSLA")

    def test_agent_research_result_has_chunks_indexed(self):
        result = self._run_agent(_mock_embedding_provider())
        self.assertGreater(result["research_result"]["chunks_indexed"], 0)

    def test_agent_research_result_has_contexts_list(self):
        result = self._run_agent(_mock_embedding_provider())
        self.assertIsInstance(result["research_result"]["contexts"], list)

    def test_agent_contexts_have_required_keys(self):
        result = self._run_agent(_mock_embedding_provider())
        for ctx in result["research_result"]["contexts"]:
            self.assertIn("query", ctx)
            self.assertIn("chunks_returned", ctx)
            self.assertIn("combined_text", ctx)

    def test_agent_no_documents_returns_error(self):
        from agents.research_agent import research_agent
        result = research_agent({"documents": [], "raw_data": {}})
        self.assertIn("error", result["research_result"])

    def test_agent_no_company_returns_error(self):
        from agents.research_agent import research_agent
        result = research_agent({"documents": [self.doc], "raw_data": {}})
        self.assertIn("error", result["research_result"])


if __name__ == "__main__":
    unittest.main(verbosity=2)
