"""
LEVEL 2 — INTEGRATION TESTS
Scope : Services wired together on real temp filesystem.
        EmbeddingProvider mocked to avoid model load time.
        All other service interactions are real.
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
from models.exceptions import VectorStoreError
from models.research_context import ResearchContext
from services.chunking_service import ChunkingService
from services.document_parser import clean_text, parse_html
from services.embedding_service import EmbeddingService
from services.providers.embedding_provider import EmbeddingProvider
from services.providers.vector_store_provider import InMemoryVectorStoreProvider
from services.rag_service import RAGService
from services.research_service import ResearchService
from services.retrieval_service import RetrievalService
from services.vector_store_service import VectorStoreService

CONFIG = AppConfig()

SAMPLE_HTML = (
    "<html><body>"
    "<script>remove</script>"
    "<h1>Item 1. Business</h1>"
    "<p>Tesla designs and manufactures electric vehicles and energy storage products.</p>"
    "<h2>Item 1A. Risk Factors</h2>"
    "<p>We face intense competition from legacy automakers and new EV entrants globally.</p>"
    "<h2>Item 7. Management Discussion and Analysis</h2>"
    "<p>Revenue increased 51 percent year-over-year driven by record vehicle deliveries.</p>"
    "<p>Gross margin improved to 25 percent due to manufacturing efficiencies.</p>"
    "</body></html>"
)


def _mock_provider(dim=8):
    """Returns a deterministic mock embedding provider."""
    provider = MagicMock(spec=EmbeddingProvider)
    counter = [0]
    def _embed(texts):
        results = []
        for _ in texts:
            v = [float((counter[0] + i) % 10) / 10.0 for i in range(dim)]
            counter[0] += 1
            results.append(v)
        return results
    provider.embed.side_effect = _embed
    return provider


def _make_doc(tmpdir: str, ticker: str = "TSLA", html: str = SAMPLE_HTML) -> Document:
    path = os.path.join(tmpdir, f"{ticker}.htm")
    with open(path, "w", encoding="utf-8") as f:
        f.write(html)
    return Document(metadata=DocumentMetadata(
        ticker=ticker, cik="1318605",
        accession_number=f"0001318605-23-000010",
        document_type=DocumentType.FILING_10K,
        source_url="https://sec.gov/test",
        downloaded_at=datetime.now(timezone.utc),
        file_path=path,
        file_size_bytes=len(html),
    ))


# ── Parser → Chunker pipeline ─────────────────────────────────────────────────

class TestParserChunkerIntegration(unittest.TestCase):

    def setUp(self):
        self.tmpdir = tempfile.mkdtemp()
        self.doc = _make_doc(self.tmpdir)
        self.chunker = ChunkingService(CONFIG)

    def test_parse_then_chunk_produces_chunks(self):
        raw = parse_html(SAMPLE_HTML)
        cleaned = clean_text(raw)
        chunks = self.chunker.chunk(self.doc, cleaned)
        self.assertGreater(len(chunks), 0)

    def test_script_content_not_in_any_chunk(self):
        raw = parse_html(SAMPLE_HTML)
        cleaned = clean_text(raw)
        chunks = self.chunker.chunk(self.doc, cleaned)
        for chunk in chunks:
            self.assertNotIn("remove", chunk.text)

    def test_all_chunks_have_correct_ticker(self):
        raw = parse_html(SAMPLE_HTML)
        cleaned = clean_text(raw)
        chunks = self.chunker.chunk(self.doc, cleaned)
        self.assertTrue(all(c.metadata.ticker == "TSLA" for c in chunks))

    def test_section_labels_assigned(self):
        raw = parse_html(SAMPLE_HTML)
        cleaned = clean_text(raw)
        chunks = self.chunker.chunk(self.doc, cleaned)
        sections = {c.metadata.section for c in chunks}
        self.assertTrue(len(sections) > 0)
        self.assertTrue(all(isinstance(s, str) for s in sections))


# ── Chunker → EmbeddingService pipeline ──────────────────────────────────────

class TestChunkerEmbedderIntegration(unittest.TestCase):

    def setUp(self):
        self.tmpdir = tempfile.mkdtemp()
        self.doc = _make_doc(self.tmpdir)
        self.chunker = ChunkingService(CONFIG)
        self.embedder = EmbeddingService(CONFIG, _mock_provider())

    def test_chunks_have_embeddings_after_embed(self):
        raw = parse_html(SAMPLE_HTML)
        chunks = self.chunker.chunk(self.doc, clean_text(raw))
        self.embedder.embed_chunks(chunks)
        self.assertTrue(all(c.embedding is not None for c in chunks))

    def test_embedding_dimension_consistent(self):
        raw = parse_html(SAMPLE_HTML)
        chunks = self.chunker.chunk(self.doc, clean_text(raw))
        self.embedder.embed_chunks(chunks)
        dims = {len(c.embedding) for c in chunks}
        self.assertEqual(len(dims), 1)

    def test_each_chunk_has_unique_embedding(self):
        raw = parse_html(SAMPLE_HTML)
        chunks = self.chunker.chunk(self.doc, clean_text(raw))
        self.embedder.embed_chunks(chunks)
        embeddings = [tuple(c.embedding) for c in chunks]
        # With deterministic counter-based mock, each embedding is unique
        self.assertEqual(len(embeddings), len(set(embeddings)))


# ── VectorStoreService (full ingestion) ───────────────────────────────────────

class TestVectorStoreServiceIntegration(unittest.TestCase):

    def setUp(self):
        self.tmpdir = tempfile.mkdtemp()
        self.provider = _mock_provider()
        self.store = InMemoryVectorStoreProvider()
        self.service = VectorStoreService(CONFIG, self.provider, self.store)

    def test_index_returns_positive_count(self):
        doc = _make_doc(self.tmpdir)
        n = self.service.index([doc])
        self.assertGreater(n, 0)

    def test_store_count_matches_indexed(self):
        doc = _make_doc(self.tmpdir)
        n = self.service.index([doc])
        self.assertEqual(self.store.count, n)

    def test_missing_file_skipped_gracefully(self):
        doc = _make_doc(self.tmpdir)
        from dataclasses import replace
        bad_meta = replace(doc.metadata, file_path="/nonexistent/path.htm")
        bad_doc = Document(metadata=bad_meta)
        n = self.service.index([bad_doc])
        self.assertEqual(n, 0)

    def test_multiple_documents_all_indexed(self):
        doc1 = _make_doc(self.tmpdir, "TSLA")
        doc2 = _make_doc(self.tmpdir, "AAPL")
        n = self.service.index([doc1, doc2])
        self.assertGreater(n, 0)
        self.assertEqual(self.store.count, n)

    def test_indexed_chunks_have_embeddings(self):
        doc = _make_doc(self.tmpdir)
        self.service.index([doc])
        # Access internal store chunks
        for chunk in self.store._chunks:
            self.assertIsNotNone(chunk.embedding)


# ── RetrievalService ──────────────────────────────────────────────────────────

class TestRetrievalServiceIntegration(unittest.TestCase):

    def setUp(self):
        self.tmpdir = tempfile.mkdtemp()
        self.provider = _mock_provider()
        self.store = InMemoryVectorStoreProvider()
        vs = VectorStoreService(CONFIG, self.provider, self.store)
        vs.index([_make_doc(self.tmpdir, "TSLA")])
        self.retrieval = RetrievalService(self.store, CONFIG, self.provider)

    def test_retrieve_returns_list(self):
        result = self.retrieval.retrieve("revenue growth", "TSLA")
        self.assertIsInstance(result, list)

    def test_retrieve_filters_by_ticker(self):
        result = self.retrieval.retrieve("revenue growth", "TSLA")
        self.assertTrue(all(c.metadata.ticker == "TSLA" for c in result))

    def test_retrieve_wrong_ticker_returns_empty(self):
        result = self.retrieval.retrieve("revenue growth", "AAPL")
        self.assertEqual(result, [])

    def test_retrieve_returns_document_chunks(self):
        result = self.retrieval.retrieve("revenue growth", "TSLA")
        for item in result:
            self.assertIsInstance(item, DocumentChunk)

    def test_retrieve_respects_top_k(self):
        result = self.retrieval.retrieve("revenue growth", "TSLA")
        self.assertLessEqual(len(result), CONFIG.top_k_results)


# ── RAGService ────────────────────────────────────────────────────────────────

class TestRAGServiceIntegration(unittest.TestCase):

    def setUp(self):
        self.tmpdir = tempfile.mkdtemp()
        self.provider = _mock_provider()
        self.store = InMemoryVectorStoreProvider()
        self.rag = RAGService(CONFIG, self.provider, self.store)
        self.doc = _make_doc(self.tmpdir)

    def test_index_returns_positive_count(self):
        n = self.rag.index([self.doc])
        self.assertGreater(n, 0)

    def test_query_returns_research_context(self):
        self.rag.index([self.doc])
        ctx = self.rag.query("revenue growth", "TSLA")
        self.assertIsInstance(ctx, ResearchContext)

    def test_query_ticker_uppercased(self):
        self.rag.index([self.doc])
        ctx = self.rag.query("revenue", "tsla")
        self.assertEqual(ctx.ticker, "TSLA")

    def test_query_preserves_query_string(self):
        self.rag.index([self.doc])
        ctx = self.rag.query("risk factors", "TSLA")
        self.assertEqual(ctx.query, "risk factors")

    def test_query_chunks_are_document_chunks(self):
        self.rag.index([self.doc])
        ctx = self.rag.query("revenue growth", "TSLA")
        for chunk in ctx.chunks:
            self.assertIsInstance(chunk, DocumentChunk)

    def test_combined_text_non_empty_after_index(self):
        self.rag.index([self.doc])
        ctx = self.rag.query("revenue growth", "TSLA")
        self.assertGreater(len(ctx.combined_text), 0)


# ── ResearchService facade ────────────────────────────────────────────────────

class TestResearchServiceFacade(unittest.TestCase):

    def setUp(self):
        self.tmpdir = tempfile.mkdtemp()
        self.provider = _mock_provider()
        self.store = InMemoryVectorStoreProvider()
        self.service = ResearchService(CONFIG, self.provider, self.store)
        self.doc = _make_doc(self.tmpdir)

    def test_index_documents_returns_count(self):
        n = self.service.index_documents([self.doc])
        self.assertGreater(n, 0)

    def test_search_returns_research_context(self):
        self.service.index_documents([self.doc])
        ctx = self.service.search("revenue growth", "TSLA")
        self.assertIsInstance(ctx, ResearchContext)

    def test_facade_delegates_to_rag(self):
        n = self.service.index_documents([self.doc])
        ctx = self.service.search("risk factors", "TSLA")
        self.assertGreater(n, 0)
        self.assertIsInstance(ctx, ResearchContext)


if __name__ == "__main__":
    unittest.main(verbosity=2)
