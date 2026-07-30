"""
LEVEL 4 — ACCEPTANCE TESTS  (Phase 6)
Scope : Verify every Phase 6 exit criterion from the specification.
        Each test class maps to one named acceptance criterion (AC).
        EmbeddingProvider is mocked — no model download, runs fully offline.

Phase 6 Exit Criteria:
  AC-1  HTML documents are parsed and noise tags removed
  AC-2  Text is cleaned and normalised before chunking
  AC-3  Chunking produces non-overlapping, size-bounded chunks with metadata
  AC-4  SEC section labels are detected and attached to chunks
  AC-5  Embeddings are generated and attached to every chunk
  AC-6  Vector store indexes chunks and supports cosine similarity search
  AC-7  Retrieval is scoped to a single ticker (no cross-ticker leakage)
  AC-8  RAGService returns typed ResearchContext domain objects (not dicts)
  AC-9  research_agent populates state correctly and handles missing input
  AC-10 RAG layer has no acquisition-layer concerns (clean architecture)
"""
import os
import sys
import tempfile
import unittest
from datetime import datetime, timezone
from pathlib import Path
from unittest.mock import MagicMock

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))

from config import AppConfig
from models.document import Document, DocumentMetadata, DocumentType
from models.document_chunk import ChunkMetadata, DocumentChunk
from models.exceptions import VectorStoreError
from models.research_context import ResearchContext
from services.chunking_service import ChunkingService, detect_section
from services.document_parser import clean_text, parse_html
from services.embedding_service import EmbeddingService
from services.providers.embedding_provider import EmbeddingProvider
from services.providers.vector_store_provider import InMemoryVectorStoreProvider
from services.rag_service import RAGService
from services.retrieval_service import RetrievalService
from services.vector_store_service import VectorStoreService

CONFIG = AppConfig()

_SEC_HTML = """
<html><body>
<script>remove this js</script>
<style>.x { color: red }</style>
<nav>Navigation menu</nav>
<header>Site header</header>
<h1>Item 1. Business</h1>
<p>Tesla, Inc. designs, develops, manufactures, leases, and sells electric vehicles
and energy generation and storage systems globally.</p>
<h2>Item 1A. Risk Factors</h2>
<p>We face intense competition from legacy automakers and new EV entrants.
Supply chain disruptions could materially impact our production volumes.</p>
<h2>Item 7. Management Discussion and Analysis</h2>
<p>Total revenues increased 51 percent year-over-year to 81.5 billion dollars.
Automotive gross margin was 25.6 percent reflecting manufacturing efficiencies.</p>
<h2>Item 8. Financial Statements</h2>
<p>Cash and cash equivalents totaled 22.2 billion dollars at year end.
Total debt outstanding was 1.6 billion dollars.</p>
<footer>Page footer</footer>
</body></html>
"""


def _mock_provider(dim: int = 16) -> EmbeddingProvider:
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


def _make_doc(tmpdir: str, ticker: str = "TSLA", html: str = _SEC_HTML) -> Document:
    path = os.path.join(tmpdir, f"{ticker}.htm")
    Path(path).write_text(html, encoding="utf-8")
    return Document(metadata=DocumentMetadata(
        ticker=ticker, cik="1318605",
        accession_number="0001318605-23-000010",
        document_type=DocumentType.FILING_10K,
        source_url="https://www.sec.gov/test",
        downloaded_at=datetime.now(timezone.utc),
        file_path=path,
        file_size_bytes=len(html),
    ))


def _make_chunk(text: str = "sample text content", ticker: str = "TSLA",
                embedding=None) -> DocumentChunk:
    return DocumentChunk(
        chunk_id="test-id",
        text=text,
        metadata=ChunkMetadata(
            ticker=ticker, cik="1318605",
            accession_number="0001318605-23-000010",
            document_type=DocumentType.FILING_10K,
            section="General", chunk_index=0, total_chunks=1,
        ),
        embedding=embedding,
    )


# ── AC-1: HTML documents are parsed and noise tags removed ────────────────────

class TestAC1_HTMLParsingRemovesNoise(unittest.TestCase):
    """
    AC-1: parse_html must strip all noise tags (script, style, nav, header,
    footer, noscript, iframe) and return only meaningful text content.
    """

    NOISE_TAGS = ["script", "style", "nav", "header", "footer", "noscript", "iframe"]

    def setUp(self):
        self.result = parse_html(_SEC_HTML)

    def test_ac1_script_content_removed(self):
        self.assertNotIn("remove this js", self.result)

    def test_ac1_style_content_removed(self):
        self.assertNotIn("color: red", self.result)

    def test_ac1_nav_content_removed(self):
        self.assertNotIn("Navigation menu", self.result)

    def test_ac1_header_content_removed(self):
        self.assertNotIn("Site header", self.result)

    def test_ac1_footer_content_removed(self):
        self.assertNotIn("Page footer", self.result)

    def test_ac1_business_content_preserved(self):
        self.assertIn("Tesla", self.result)

    def test_ac1_returns_string(self):
        self.assertIsInstance(self.result, str)

    def test_ac1_all_noise_tag_names_absent_from_output(self):
        for tag in self.NOISE_TAGS:
            self.assertNotIn(f"<{tag}", self.result.lower())


# ── AC-2: Text is cleaned and normalised before chunking ─────────────────────

class TestAC2_TextCleaningAndNormalisation(unittest.TestCase):
    """
    AC-2: clean_text must normalise unicode punctuation, collapse whitespace,
    remove duplicate lines, and drop noise-only lines.
    """

    def test_ac2_smart_quotes_normalised(self):
        result = clean_text("\u2018hello\u2019 and \u201cworld\u201d")
        self.assertIn("'hello'", result)
        self.assertIn('"world"', result)

    def test_ac2_em_dash_normalised(self):
        result = clean_text("revenue\u2014growth trend analysis")
        self.assertIn("revenue-growth", result)

    def test_ac2_en_dash_normalised(self):
        result = clean_text("fiscal year 2022\u20132023 results")
        self.assertIn("2022-2023", result)

    def test_ac2_duplicate_lines_deduplicated(self):
        text = "Tesla, Inc.\nTesla, Inc.\nRevenue increased significantly."
        result = clean_text(text)
        self.assertEqual(result.count("Tesla, Inc."), 1)

    def test_ac2_pure_digit_lines_removed(self):
        result = clean_text("99999\nRevenue increased significantly this year.")
        self.assertNotIn("99999", result)

    def test_ac2_short_lines_removed(self):
        result = clean_text("ok\nThis is a valid sentence with enough content.")
        lines = result.splitlines()
        self.assertFalse(any(len(l.strip()) < 4 for l in lines if l.strip()))

    def test_ac2_excess_blank_lines_collapsed(self):
        result = clean_text("line one content\n\n\n\n\nline two content here")
        self.assertNotIn("\n\n\n", result)

    def test_ac2_output_is_non_empty_for_valid_input(self):
        result = clean_text("This is a valid sentence with enough content.")
        self.assertGreater(len(result), 0)


# ── AC-3: Chunking produces size-bounded chunks with correct metadata ─────────

class TestAC3_ChunkingProducesBoundedChunksWithMetadata(unittest.TestCase):
    """
    AC-3: ChunkingService must produce chunks that:
    - Do not exceed chunk_size characters
    - Carry correct ticker, accession_number, chunk_index, total_chunks
    - Have unique chunk_ids
    - Have no embeddings attached (embedding is not chunker's responsibility)
    """

    def setUp(self):
        self.tmpdir = tempfile.mkdtemp()
        self.doc = _make_doc(self.tmpdir)
        self.service = ChunkingService(CONFIG)
        raw = parse_html(_SEC_HTML)
        self.chunks = self.service.chunk(self.doc, clean_text(raw))

    def test_ac3_produces_at_least_one_chunk(self):
        self.assertGreater(len(self.chunks), 0)

    def test_ac3_no_chunk_exceeds_chunk_size(self):
        for chunk in self.chunks:
            self.assertLessEqual(len(chunk.text), CONFIG.chunk_size,
                                 f"Chunk exceeds size limit: {len(chunk.text)} > {CONFIG.chunk_size}")

    def test_ac3_all_chunks_carry_correct_ticker(self):
        self.assertTrue(all(c.metadata.ticker == "TSLA" for c in self.chunks))

    def test_ac3_all_chunks_carry_correct_accession_number(self):
        self.assertTrue(all(
            c.metadata.accession_number == "0001318605-23-000010"
            for c in self.chunks
        ))

    def test_ac3_chunk_indices_are_sequential_from_zero(self):
        indices = [c.metadata.chunk_index for c in self.chunks]
        self.assertEqual(indices, list(range(len(self.chunks))))

    def test_ac3_total_chunks_field_matches_actual_count(self):
        total = len(self.chunks)
        self.assertTrue(all(c.metadata.total_chunks == total for c in self.chunks))

    def test_ac3_chunk_ids_are_unique(self):
        ids = [c.chunk_id for c in self.chunks]
        self.assertEqual(len(ids), len(set(ids)))

    def test_ac3_no_embeddings_attached_by_chunker(self):
        self.assertTrue(all(c.embedding is None for c in self.chunks))

    def test_ac3_empty_text_returns_empty_list(self):
        self.assertEqual(self.service.chunk(self.doc, ""), [])


# ── AC-4: SEC section labels detected and attached ────────────────────────────

class TestAC4_SECSectionDetection(unittest.TestCase):
    """
    AC-4: detect_section must correctly identify all standard SEC 10-K
    sections (Item 1, 1A, 1B, 2, 3, 7, 7A, 8, 9) and fall back to
    'General' for unrecognised text.
    """

    SECTION_MAP = [
        ("Item 1. Business overview of the company", "Business"),
        ("Item 1A. Risk Factors facing the company", "Risk Factors"),
        ("Item 1B. Unresolved Staff Comments from SEC", "Unresolved Staff Comments"),
        ("Item 2. Properties owned and leased", "Properties"),
        ("Item 3. Legal Proceedings pending", "Legal Proceedings"),
        ("Item 7. Management Discussion and Analysis", "MD&A"),
        ("Item 7A. Quantitative Market Risk disclosures", "Market Risk"),
        ("Item 8. Financial Statements and data", "Financial Statements"),
        ("Item 9. Controls and Procedures disclosure", "Controls and Procedures"),
    ]

    def test_ac4_all_standard_sections_detected(self):
        for text, expected in self.SECTION_MAP:
            with self.subTest(text=text):
                self.assertEqual(detect_section(text), expected)

    def test_ac4_unknown_text_returns_general(self):
        self.assertEqual(detect_section("Some random paragraph with no item header."), "General")

    def test_ac4_item_1a_takes_priority_over_item_1(self):
        self.assertEqual(detect_section("Item 1A. Risk Factors"), "Risk Factors")
        self.assertNotEqual(detect_section("Item 1A. Risk Factors"), "Business")

    def test_ac4_item_7a_takes_priority_over_item_7(self):
        self.assertEqual(detect_section("Item 7A. Market Risk"), "Market Risk")
        self.assertNotEqual(detect_section("Item 7A. Market Risk"), "MD&A")

    def test_ac4_section_labels_attached_to_chunks_after_chunking(self):
        tmpdir = tempfile.mkdtemp()
        doc = _make_doc(tmpdir)
        chunks = ChunkingService(CONFIG).chunk(doc, clean_text(parse_html(_SEC_HTML)))
        sections = {c.metadata.section for c in chunks}
        self.assertTrue(all(isinstance(s, str) and len(s) > 0 for s in sections))


# ── AC-5: Embeddings generated and attached to every chunk ───────────────────

class TestAC5_EmbeddingsGeneratedAndAttached(unittest.TestCase):
    """
    AC-5: EmbeddingService must attach a non-empty float vector to every
    chunk. The provider is called exactly once per batch. Dimension must
    be consistent across all chunks.
    """

    def setUp(self):
        self.provider = _mock_provider(dim=16)
        self.service = EmbeddingService(CONFIG, self.provider)
        self.chunks = [_make_chunk(f"text {i}") for i in range(5)]
        self.service.embed_chunks(self.chunks)

    def test_ac5_every_chunk_has_embedding(self):
        self.assertTrue(all(c.embedding is not None for c in self.chunks))

    def test_ac5_embeddings_are_float_lists(self):
        for chunk in self.chunks:
            self.assertIsInstance(chunk.embedding, list)
            self.assertTrue(all(isinstance(v, float) for v in chunk.embedding))

    def test_ac5_embedding_dimension_is_consistent(self):
        dims = {len(c.embedding) for c in self.chunks}
        self.assertEqual(len(dims), 1)

    def test_ac5_provider_called_exactly_once(self):
        self.provider.embed.assert_called_once()

    def test_ac5_all_chunk_texts_passed_in_single_call(self):
        texts = self.provider.embed.call_args[0][0]
        self.assertEqual(len(texts), 5)

    def test_ac5_empty_chunk_list_does_not_call_provider(self):
        provider = _mock_provider()
        EmbeddingService(CONFIG, provider).embed_chunks([])
        provider.embed.assert_not_called()

    def test_ac5_returns_same_list_object(self):
        provider = _mock_provider()
        chunks = [_make_chunk()]
        result = EmbeddingService(CONFIG, provider).embed_chunks(chunks)
        self.assertIs(result, chunks)


# ── AC-6: Vector store indexes and supports cosine similarity search ──────────

class TestAC6_VectorStoreIndexAndSearch(unittest.TestCase):
    """
    AC-6: InMemoryVectorStoreProvider must:
    - Accept chunks with embeddings and track count
    - Reject chunks without embeddings
    - Return top-k results ranked by cosine similarity
    - Support clear() to reset state
    """

    def test_ac6_index_accepts_embedded_chunks(self):
        store = InMemoryVectorStoreProvider()
        store.index([_make_chunk(embedding=[1.0, 0.0, 0.0])])
        self.assertEqual(store.count, 1)

    def test_ac6_index_rejects_chunks_without_embedding(self):
        store = InMemoryVectorStoreProvider()
        with self.assertRaises(VectorStoreError):
            store.index([_make_chunk(embedding=None)])

    def test_ac6_search_returns_top_k_results(self):
        store = InMemoryVectorStoreProvider()
        store.index([_make_chunk(embedding=[float(i), 0.0, 0.0]) for i in range(10)])
        result = store.search([1.0, 0.0, 0.0], top_k=3)
        self.assertLessEqual(len(result), 3)

    def test_ac6_cosine_similarity_ranks_aligned_chunk_first(self):
        store = InMemoryVectorStoreProvider()
        aligned = _make_chunk("aligned", embedding=[1.0, 0.0, 0.0])
        orthogonal = _make_chunk("orthogonal", embedding=[0.0, 1.0, 0.0])
        store.index([orthogonal, aligned])
        result = store.search([1.0, 0.0, 0.0], top_k=2)
        self.assertEqual(result[0].text, "aligned")

    def test_ac6_empty_store_returns_empty_list(self):
        store = InMemoryVectorStoreProvider()
        self.assertEqual(store.search([1.0, 0.0], top_k=5), [])

    def test_ac6_clear_resets_store_to_zero(self):
        store = InMemoryVectorStoreProvider()
        store.index([_make_chunk(embedding=[1.0, 0.0])])
        store.clear()
        self.assertEqual(store.count, 0)
        self.assertEqual(store.search([1.0, 0.0], top_k=5), [])

    def test_ac6_search_returns_document_chunk_instances(self):
        store = InMemoryVectorStoreProvider()
        store.index([_make_chunk(embedding=[1.0, 0.0])])
        result = store.search([1.0, 0.0], top_k=1)
        self.assertIsInstance(result[0], DocumentChunk)


# ── AC-7: Retrieval scoped to single ticker — no cross-ticker leakage ─────────

class TestAC7_TickerIsolationInRetrieval(unittest.TestCase):
    """
    AC-7: RetrievalService.retrieve() must only return chunks whose
    metadata.ticker matches the requested ticker. Chunks from other
    tickers must never appear in results.
    """

    def setUp(self):
        self.tmpdir = tempfile.mkdtemp()
        self.provider = _mock_provider()
        self.store = InMemoryVectorStoreProvider()
        vs = VectorStoreService(CONFIG, self.provider, self.store)
        vs.index([_make_doc(self.tmpdir, "TSLA"), _make_doc(self.tmpdir, "AAPL")])
        self.retrieval = RetrievalService(self.store, CONFIG, self.provider)

    def test_ac7_tsla_query_returns_only_tsla_chunks(self):
        result = self.retrieval.retrieve("revenue growth", "TSLA")
        self.assertTrue(all(c.metadata.ticker == "TSLA" for c in result))

    def test_ac7_aapl_query_returns_only_aapl_chunks(self):
        result = self.retrieval.retrieve("revenue growth", "AAPL")
        self.assertTrue(all(c.metadata.ticker == "AAPL" for c in result))

    def test_ac7_unknown_ticker_returns_empty(self):
        result = self.retrieval.retrieve("revenue growth", "MSFT")
        self.assertEqual(result, [])

    def test_ac7_lowercase_ticker_normalised_to_uppercase(self):
        result_upper = self.retrieval.retrieve("revenue growth", "TSLA")
        result_lower = self.retrieval.retrieve("revenue growth", "tsla")
        self.assertEqual(len(result_upper), len(result_lower))

    def test_ac7_no_tsla_chunks_in_aapl_results(self):
        result = self.retrieval.retrieve("revenue growth", "AAPL")
        self.assertFalse(any(c.metadata.ticker == "TSLA" for c in result))

    def test_ac7_results_respect_top_k_config(self):
        result = self.retrieval.retrieve("revenue growth", "TSLA")
        self.assertLessEqual(len(result), CONFIG.top_k_results)


# ── AC-8: RAGService returns typed ResearchContext domain objects ──────────────

class TestAC8_TypedResearchContextReturned(unittest.TestCase):
    """
    AC-8: RAGService.query() must return a ResearchContext domain object —
    not a dict, not a string. All fields must be correctly typed and populated.
    """

    def setUp(self):
        self.tmpdir = tempfile.mkdtemp()
        self.rag = RAGService(CONFIG, _mock_provider(), InMemoryVectorStoreProvider())
        self.rag.index([_make_doc(self.tmpdir)])

    def test_ac8_query_returns_research_context_instance(self):
        ctx = self.rag.query("revenue growth", "TSLA")
        self.assertIsInstance(ctx, ResearchContext)

    def test_ac8_context_is_not_a_dict(self):
        ctx = self.rag.query("revenue growth", "TSLA")
        self.assertNotIsInstance(ctx, dict)

    def test_ac8_context_query_field_is_string(self):
        ctx = self.rag.query("revenue growth", "TSLA")
        self.assertIsInstance(ctx.query, str)

    def test_ac8_context_ticker_field_is_string(self):
        ctx = self.rag.query("revenue growth", "TSLA")
        self.assertIsInstance(ctx.ticker, str)

    def test_ac8_context_chunks_field_is_list(self):
        ctx = self.rag.query("revenue growth", "TSLA")
        self.assertIsInstance(ctx.chunks, list)

    def test_ac8_context_chunks_are_document_chunk_instances(self):
        ctx = self.rag.query("revenue growth", "TSLA")
        for chunk in ctx.chunks:
            self.assertIsInstance(chunk, DocumentChunk)

    def test_ac8_context_is_frozen_immutable(self):
        ctx = self.rag.query("revenue growth", "TSLA")
        with self.assertRaises(Exception):
            ctx.ticker = "AAPL"  # type: ignore[misc]

    def test_ac8_combined_text_property_returns_string(self):
        ctx = self.rag.query("revenue growth", "TSLA")
        self.assertIsInstance(ctx.combined_text, str)

    def test_ac8_ticker_is_uppercased_in_returned_context(self):
        ctx = self.rag.query("revenue growth", "tsla")
        self.assertEqual(ctx.ticker, "TSLA")


# ── AC-9: research_agent populates state and handles missing input ─────────────

class TestAC9_ResearchAgentStateContract(unittest.TestCase):
    """
    AC-9: research_agent() must:
    - Return state with 'research_result' key always
    - Populate ticker, chunks_indexed, contexts on success
    - Return a graceful error dict when documents or company are missing
    - Never raise an unhandled exception
    """

    def setUp(self):
        self.tmpdir = tempfile.mkdtemp()
        self.doc = _make_doc(self.tmpdir)

    def _run(self, documents, company=None) -> dict:
        from agents.research_agent import research_agent
        from models.company import Company
        import unittest.mock as mock

        if company is None:
            company = Company(
                company_name="Tesla, Inc.", ticker="TSLA", cik="1318605",
                exchange="NASDAQ", sector="Consumer Cyclical",
                industry="Auto Manufacturers", country="United States",
            )

        store = InMemoryVectorStoreProvider()
        rag = RAGService(CONFIG, _mock_provider(), store)

        with mock.patch("agents.research_agent.RAGService", return_value=rag):
            return research_agent({
                "documents": documents,
                "raw_data": {"company": company} if company else {},
            })

    def test_ac9_result_always_has_research_result_key(self):
        result = self._run([self.doc])
        self.assertIn("research_result", result)

    def test_ac9_success_result_has_ticker(self):
        result = self._run([self.doc])
        self.assertEqual(result["research_result"]["ticker"], "TSLA")

    def test_ac9_success_result_has_chunks_indexed_positive(self):
        result = self._run([self.doc])
        self.assertGreater(result["research_result"]["chunks_indexed"], 0)

    def test_ac9_success_result_has_five_contexts(self):
        result = self._run([self.doc])
        self.assertEqual(len(result["research_result"]["contexts"]), 5)

    def test_ac9_each_context_has_query_key(self):
        result = self._run([self.doc])
        for ctx in result["research_result"]["contexts"]:
            self.assertIn("query", ctx)

    def test_ac9_each_context_has_chunks_returned_key(self):
        result = self._run([self.doc])
        for ctx in result["research_result"]["contexts"]:
            self.assertIn("chunks_returned", ctx)

    def test_ac9_each_context_has_combined_text_key(self):
        result = self._run([self.doc])
        for ctx in result["research_result"]["contexts"]:
            self.assertIn("combined_text", ctx)

    def test_ac9_empty_documents_returns_error(self):
        from agents.research_agent import research_agent
        result = research_agent({"documents": [], "raw_data": {}})
        self.assertIn("error", result["research_result"])

    def test_ac9_missing_company_returns_error(self):
        from agents.research_agent import research_agent
        result = research_agent({"documents": [self.doc], "raw_data": {}})
        self.assertIn("error", result["research_result"])

    def test_ac9_no_unhandled_exception_on_empty_state(self):
        from agents.research_agent import research_agent
        try:
            research_agent({"documents": [], "raw_data": {}})
        except Exception as exc:
            self.fail(f"research_agent raised an unhandled exception: {exc}")


# ── AC-10: RAG layer has no acquisition-layer concerns ────────────────────────

class TestAC10_CleanArchitectureBoundaries(unittest.TestCase):
    """
    AC-10: The RAG pipeline files must not import or reference acquisition-layer
    concerns (httpx, DocumentProvider, DocumentService, StorageProvider).
    Domain models remain independent of infrastructure.
    """

    RAG_FILES = [
        "services/rag_service.py",
        "services/retrieval_service.py",
        "services/vector_store_service.py",
        "services/chunking_service.py",
        "services/document_parser.py",
        "services/embedding_service.py",
    ]

    FORBIDDEN_IN_RAG = [
        "httpx", "DocumentProvider", "DocumentService",
        "StorageProvider", "LocalStorageProvider",
        "sec_provider", "EdgarProvider",
    ]

    DOMAIN_FILES = [
        "models/document_chunk.py",
        "models/research_context.py",
    ]

    FORBIDDEN_IN_DOMAIN = [
        "httpx", "sentence_transformers", "langchain",
        "langgraph", "openai", "numpy",
    ]

    def _read(self, path: str) -> str:
        return Path(path).read_text(encoding="utf-8")

    def test_ac10_rag_files_have_no_acquisition_imports(self):
        for filepath in self.RAG_FILES:
            src = self._read(filepath)
            for forbidden in self.FORBIDDEN_IN_RAG:
                self.assertNotIn(
                    forbidden, src,
                    f"Acquisition concern '{forbidden}' found in {filepath}"
                )

    def test_ac10_domain_models_have_no_infrastructure_imports(self):
        for filepath in self.DOMAIN_FILES:
            src = self._read(filepath)
            for forbidden in self.FORBIDDEN_IN_DOMAIN:
                self.assertNotIn(
                    forbidden, src,
                    f"Infrastructure import '{forbidden}' found in {filepath}"
                )

    def test_ac10_document_chunk_model_is_pure_dataclass(self):
        src = self._read("models/document_chunk.py")
        self.assertIn("@dataclass", src)
        self.assertNotIn("import httpx", src)
        self.assertNotIn("import requests", src)

    def test_ac10_research_context_model_is_pure_dataclass(self):
        src = self._read("models/research_context.py")
        self.assertIn("@dataclass", src)
        self.assertNotIn("import httpx", src)

    def test_ac10_rag_service_depends_on_providers_not_concrete_classes(self):
        src = self._read("services/rag_service.py")
        self.assertIn("EmbeddingProvider", src)
        self.assertIn("VectorStoreProvider", src)

    def test_ac10_retrieval_service_depends_on_provider_abstractions(self):
        src = self._read("services/retrieval_service.py")
        self.assertIn("VectorStoreProvider", src)
        self.assertIn("EmbeddingProvider", src)


if __name__ == "__main__":
    unittest.main(verbosity=2)
