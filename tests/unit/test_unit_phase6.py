"""
LEVEL 1 — UNIT TESTS
Scope : Every function and class tested in isolation.
        Zero real I/O. All external dependencies mocked.
"""
import os
import sys
import unittest
from datetime import datetime, timezone
from unittest.mock import MagicMock, patch

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))

from config import AppConfig
from models.document import Document, DocumentMetadata, DocumentType
from models.document_chunk import ChunkMetadata, DocumentChunk
from models.exceptions import EmbeddingError, ParsingError, VectorStoreError
from models.research_context import ResearchContext
from services.chunking_service import ChunkingService, chunk_text, detect_section
from services.document_parser import clean_text, parse_html
from services.embedding_service import EmbeddingService
from services.providers.embedding_provider import EmbeddingProvider
from services.providers.vector_store_provider import InMemoryVectorStoreProvider

# ── shared fixtures ────────────────────────────────────────────────────────────

CONFIG = AppConfig()

TSLA = Document(metadata=DocumentMetadata(
    ticker="TSLA", cik="1318605",
    accession_number="0001318605-23-000010",
    document_type=DocumentType.FILING_10K,
    source_url="https://sec.gov/test",
    downloaded_at=datetime.now(timezone.utc),
    file_path="/tmp/tsla.htm",
    file_size_bytes=1000,
))

SAMPLE_HTML = (
    "<html><body>"
    "<script>bad js</script>"
    "<style>.x{color:red}</style>"
    "<nav>Menu</nav>"
    "<h1>Item 1. Business</h1>"
    "<p>Tesla designs electric vehicles.</p>"
    "<h2>Item 1A. Risk Factors</h2>"
    "<p>Competition is intense globally.</p>"
    "<h2>Item 7. Management Discussion</h2>"
    "<p>Revenue increased 51 percent year-over-year.</p>"
    "</body></html>"
)

def _make_chunk(text="hello world content here", ticker="TSLA", embedding=None):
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


# ── document_parser: parse_html ────────────────────────────────────────────────

class TestParseHtml(unittest.TestCase):

    def test_removes_script_tags(self):
        result = parse_html("<html><body><script>bad</script><p>good</p></body></html>")
        self.assertNotIn("bad", result)
        self.assertIn("good", result)

    def test_removes_style_tags(self):
        result = parse_html("<html><body><style>.x{color:red}</style><p>text</p></body></html>")
        self.assertNotIn("color", result)

    def test_removes_nav_tags(self):
        result = parse_html("<html><body><nav>Menu</nav><p>content</p></body></html>")
        self.assertNotIn("Menu", result)

    def test_removes_header_footer(self):
        result = parse_html("<html><body><header>H</header><footer>F</footer><p>body</p></body></html>")
        self.assertNotIn("H", result.strip().split("\n")[0] if result.strip() else "")

    def test_extracts_paragraph_text(self):
        result = parse_html("<html><body><p>Tesla makes EVs.</p></body></html>")
        self.assertIn("Tesla makes EVs.", result)

    def test_returns_string(self):
        self.assertIsInstance(parse_html("<html><body></body></html>"), str)

    def test_empty_html_returns_string(self):
        self.assertIsInstance(parse_html(""), str)

    def test_all_discard_tags_removed(self):
        html = "<html><body><script>s</script><style>st</style><nav>n</nav><footer>f</footer><header>h</header><noscript>ns</noscript><iframe>i</iframe><p>keep</p></body></html>"
        result = parse_html(html)
        self.assertIn("keep", result)
        for noise in ["s", "st", "n", "f", "h", "ns", "i"]:
            self.assertNotIn(noise, result.replace("keep", ""))


# ── document_parser: clean_text ───────────────────────────────────────────────

class TestCleanText(unittest.TestCase):

    def test_normalises_smart_quotes(self):
        result = clean_text("\u2018hello\u2019 and \u201cworld\u201d")
        self.assertIn("'hello'", result)
        self.assertIn('"world"', result)

    def test_normalises_em_dash(self):
        result = clean_text("revenue\u2014growth")
        self.assertIn("revenue-growth", result)

    def test_normalises_en_dash(self):
        result = clean_text("2022\u20132023")
        self.assertIn("2022-2023", result)

    def test_collapses_multiple_spaces(self):
        result = clean_text("hello    world")
        self.assertIn("hello world", result)

    def test_removes_short_lines(self):
        result = clean_text("ok\nThis is a real sentence with content.")
        self.assertNotIn("\nok\n", "\n" + result + "\n")

    def test_removes_pure_digit_lines(self):
        result = clean_text("12345\nReal content here for testing.")
        self.assertNotIn("12345", result)

    def test_removes_duplicate_lines(self):
        text = "Tesla Inc.\nTesla Inc.\nRevenue increased."
        result = clean_text(text)
        self.assertEqual(result.count("Tesla Inc."), 1)

    def test_returns_non_empty_for_valid_input(self):
        result = clean_text("This is a valid sentence with enough content.")
        self.assertGreater(len(result), 0)

    def test_collapses_excess_blank_lines(self):
        result = clean_text("line one\n\n\n\n\nline two with content here")
        self.assertNotIn("\n\n\n", result)


# ── chunking_service: detect_section ──────────────────────────────────────────

class TestDetectSection(unittest.TestCase):

    def test_item_1a_is_risk_factors(self):
        self.assertEqual(detect_section("Item 1A. Risk Factors description"), "Risk Factors")

    def test_item_1_is_business(self):
        self.assertEqual(detect_section("Item 1. Business overview"), "Business")

    def test_item_7_is_mda(self):
        self.assertEqual(detect_section("Item 7. Management Discussion"), "MD&A")

    def test_item_7a_is_market_risk(self):
        self.assertEqual(detect_section("Item 7A. Quantitative Market Risk"), "Market Risk")

    def test_item_8_is_financial_statements(self):
        self.assertEqual(detect_section("Item 8. Financial Statements"), "Financial Statements")

    def test_item_3_is_legal(self):
        self.assertEqual(detect_section("Item 3. Legal Proceedings"), "Legal Proceedings")

    def test_unknown_returns_general(self):
        self.assertEqual(detect_section("Some random paragraph text here."), "General")

    def test_item_1a_takes_priority_over_item_1(self):
        # 1A must match before 1 — order in _SECTION_PATTERNS matters
        self.assertEqual(detect_section("Item 1A. Risk Factors"), "Risk Factors")
        self.assertNotEqual(detect_section("Item 1A. Risk Factors"), "Business")


# ── chunking_service: chunk_text ──────────────────────────────────────────────

class TestChunkText(unittest.TestCase):

    def test_single_short_paragraph_is_one_chunk(self):
        result = chunk_text("Short paragraph.", 800, 0)
        self.assertEqual(len(result), 1)

    def test_two_paragraphs_merged_when_within_size(self):
        text = "Para one.\n\nPara two."
        result = chunk_text(text, 800, 0)
        self.assertEqual(len(result), 1)

    def test_oversized_paragraph_split_into_multiple(self):
        long_para = "word " * 300  # ~1500 chars
        result = chunk_text(long_para, 800, 0)
        self.assertGreater(len(result), 1)

    def test_no_chunk_exceeds_chunk_size(self):
        text = ("This is a sentence. " * 50 + "\n\n") * 5
        result = chunk_text(text, 800, 0)
        for chunk in result:
            self.assertLessEqual(len(chunk), 800)

    def test_overlap_prepends_tail_of_previous(self):
        text = "First paragraph content here.\n\nSecond paragraph content here."
        result = chunk_text(text, 800, 20)
        if len(result) > 1:
            self.assertTrue(result[1].startswith(result[0][-20:].strip()[:10]))

    def test_empty_text_returns_empty_list(self):
        self.assertEqual(chunk_text("", 800, 0), [])

    def test_returns_list_of_strings(self):
        result = chunk_text("Valid content paragraph here.", 800, 0)
        self.assertIsInstance(result, list)
        for item in result:
            self.assertIsInstance(item, str)


# ── ChunkingService ────────────────────────────────────────────────────────────

class TestChunkingService(unittest.TestCase):

    def setUp(self):
        self.service = ChunkingService(CONFIG)

    def test_returns_list_of_document_chunks(self):
        chunks = self.service.chunk(TSLA, "Valid content paragraph for testing purposes.")
        self.assertIsInstance(chunks, list)
        for c in chunks:
            self.assertIsInstance(c, DocumentChunk)

    def test_empty_text_returns_empty_list(self):
        self.assertEqual(self.service.chunk(TSLA, ""), [])

    def test_metadata_ticker_matches_document(self):
        chunks = self.service.chunk(TSLA, "Valid content paragraph for testing purposes.")
        self.assertTrue(all(c.metadata.ticker == "TSLA" for c in chunks))

    def test_metadata_accession_number_preserved(self):
        chunks = self.service.chunk(TSLA, "Valid content paragraph for testing purposes.")
        self.assertTrue(all(c.metadata.accession_number == "0001318605-23-000010" for c in chunks))

    def test_chunk_index_sequential(self):
        text = ("Sentence content here. " * 60 + "\n\n") * 3
        chunks = self.service.chunk(TSLA, text)
        for i, c in enumerate(chunks):
            self.assertEqual(c.metadata.chunk_index, i)

    def test_total_chunks_correct(self):
        text = ("Sentence content here. " * 60 + "\n\n") * 3
        chunks = self.service.chunk(TSLA, text)
        total = len(chunks)
        self.assertTrue(all(c.metadata.total_chunks == total for c in chunks))

    def test_chunk_ids_are_unique(self):
        text = ("Sentence content here. " * 60 + "\n\n") * 3
        chunks = self.service.chunk(TSLA, text)
        ids = [c.chunk_id for c in chunks]
        self.assertEqual(len(ids), len(set(ids)))

    def test_no_embedding_attached_by_chunker(self):
        chunks = self.service.chunk(TSLA, "Valid content paragraph for testing purposes.")
        self.assertTrue(all(c.embedding is None for c in chunks))


# ── EmbeddingService ───────────────────────────────────────────────────────────

class TestEmbeddingService(unittest.TestCase):

    def _mock_provider(self, dim=384):
        provider = MagicMock(spec=EmbeddingProvider)
        provider.embed.side_effect = lambda texts: [[0.1] * dim for _ in texts]
        return provider

    def test_embed_chunks_attaches_embeddings(self):
        chunks = [_make_chunk("text one"), _make_chunk("text two")]
        service = EmbeddingService(CONFIG, self._mock_provider())
        result = service.embed_chunks(chunks)
        self.assertTrue(all(c.embedding is not None for c in result))

    def test_embed_chunks_returns_same_list(self):
        chunks = [_make_chunk()]
        service = EmbeddingService(CONFIG, self._mock_provider())
        result = service.embed_chunks(chunks)
        self.assertIs(result, chunks)

    def test_embed_chunks_calls_provider_once(self):
        provider = self._mock_provider()
        chunks = [_make_chunk("a"), _make_chunk("b"), _make_chunk("c")]
        EmbeddingService(CONFIG, provider).embed_chunks(chunks)
        provider.embed.assert_called_once()

    def test_embed_chunks_passes_all_texts(self):
        provider = self._mock_provider()
        chunks = [_make_chunk("text one"), _make_chunk("text two")]
        EmbeddingService(CONFIG, provider).embed_chunks(chunks)
        texts_passed = provider.embed.call_args[0][0]
        self.assertEqual(texts_passed, ["text one", "text two"])

    def test_embed_chunks_empty_list_returns_empty(self):
        provider = self._mock_provider()
        result = EmbeddingService(CONFIG, provider).embed_chunks([])
        self.assertEqual(result, [])
        provider.embed.assert_not_called()

    def test_embedding_dimension_matches_provider(self):
        chunks = [_make_chunk()]
        EmbeddingService(CONFIG, self._mock_provider(dim=384)).embed_chunks(chunks)
        self.assertEqual(len(chunks[0].embedding), 384)


# ── InMemoryVectorStoreProvider ────────────────────────────────────────────────

class TestInMemoryVectorStoreProvider(unittest.TestCase):

    def _indexed_store(self, n=3, dim=4):
        store = InMemoryVectorStoreProvider()
        chunks = [_make_chunk(f"text {i}", embedding=[float(i)] * dim) for i in range(n)]
        store.index(chunks)
        return store, chunks

    def test_index_increases_count(self):
        store, chunks = self._indexed_store(3)
        self.assertEqual(store.count, 3)

    def test_index_raises_if_no_embedding(self):
        store = InMemoryVectorStoreProvider()
        with self.assertRaises(VectorStoreError):
            store.index([_make_chunk(embedding=None)])

    def test_search_returns_list(self):
        store, _ = self._indexed_store()
        result = store.search([1.0, 1.0, 1.0, 1.0], top_k=2)
        self.assertIsInstance(result, list)

    def test_search_respects_top_k(self):
        store, _ = self._indexed_store(5)
        result = store.search([1.0, 1.0, 1.0, 1.0], top_k=2)
        self.assertLessEqual(len(result), 2)

    def test_search_empty_store_returns_empty(self):
        store = InMemoryVectorStoreProvider()
        self.assertEqual(store.search([1.0, 1.0], top_k=5), [])

    def test_clear_resets_count(self):
        store, _ = self._indexed_store(3)
        store.clear()
        self.assertEqual(store.count, 0)

    def test_search_returns_document_chunks(self):
        store, _ = self._indexed_store()
        result = store.search([1.0, 1.0, 1.0, 1.0], top_k=3)
        for item in result:
            self.assertIsInstance(item, DocumentChunk)

    def test_cosine_similarity_ranks_correctly(self):
        store = InMemoryVectorStoreProvider()
        # chunk A is aligned with query, chunk B is orthogonal
        chunk_a = _make_chunk("aligned", embedding=[1.0, 0.0, 0.0, 0.0])
        chunk_b = _make_chunk("orthogonal", embedding=[0.0, 1.0, 0.0, 0.0])
        store.index([chunk_a, chunk_b])
        result = store.search([1.0, 0.0, 0.0, 0.0], top_k=2)
        self.assertEqual(result[0].text, "aligned")


# ── ResearchContext ────────────────────────────────────────────────────────────

class TestResearchContext(unittest.TestCase):

    def test_combined_text_joins_chunks(self):
        c1 = _make_chunk("first chunk text")
        c2 = _make_chunk("second chunk text")
        ctx = ResearchContext(query="test", ticker="TSLA", chunks=[c1, c2])
        self.assertIn("first chunk text", ctx.combined_text)
        self.assertIn("second chunk text", ctx.combined_text)

    def test_combined_text_empty_when_no_chunks(self):
        ctx = ResearchContext(query="test", ticker="TSLA", chunks=[])
        self.assertEqual(ctx.combined_text, "")

    def test_ticker_stored_correctly(self):
        ctx = ResearchContext(query="q", ticker="AAPL", chunks=[])
        self.assertEqual(ctx.ticker, "AAPL")

    def test_is_frozen(self):
        ctx = ResearchContext(query="q", ticker="TSLA", chunks=[])
        with self.assertRaises(Exception):
            ctx.ticker = "AAPL"  # type: ignore[misc]


if __name__ == "__main__":
    unittest.main(verbosity=2)
