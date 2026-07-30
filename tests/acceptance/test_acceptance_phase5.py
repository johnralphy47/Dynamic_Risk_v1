"""
LEVEL 4 — ACCEPTANCE TESTS
Scope : Verify every Phase 5 exit criterion from the specification.
        Each test method is named after the exact criterion it validates.
        Unit-level doubles are used so the suite runs offline; the criteria
        being validated are architectural / behavioural, not network-dependent.

Phase 5 Exit Criteria (from spec):
  AC-1  Documents can be downloaded from SEC
  AC-2  Documents stored locally with metadata
  AC-3  DataAgent returns both filing metadata AND document references
  AC-4  No parsing or AI logic in the acquisition layer
  AC-5  Duplicate downloads are handled (idempotent)
  AC-6  Storage abstraction exists (provider pattern, swappable)
  AC-7  Typed Document domain objects returned (not raw dicts/strings)
  AC-8  TSLA, AAPL, MSFT all supported
"""
import json
import os
import sys
import tempfile
import unittest
from datetime import date
from pathlib import Path
from unittest.mock import MagicMock, patch

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))

from models.company import Company
from models.document import Document, DocumentMetadata, DocumentType
from models.filing import SECFiling, SECFilings
from services.document_service import DocumentService
from services.providers.document_provider import DocumentProvider
from services.providers.storage_provider import LocalStorageProvider, StorageProvider

# ── shared fixtures ────────────────────────────────────────────────────────────

COMPANIES = {
    "TSLA": Company("Tesla, Inc.",          "TSLA", "1318605", "NASDAQ", "Consumer Cyclical", "Auto Manufacturers",  "United States"),
    "AAPL": Company("Apple Inc.",           "AAPL", "320193",  "NASDAQ", "Technology",        "Consumer Electronics","United States"),
    "MSFT": Company("Microsoft Corporation","MSFT", "789019",  "NASDAQ", "Technology",        "Software",            "United States"),
}

def _filing(ticker: str, accession: str, doc: str, form: str = "10-K") -> SECFiling:
    cik = COMPANIES[ticker].cik
    acc_clean = accession.replace("-", "")
    return SECFiling(
        accession_number=accession,
        filing_type=form,
        filing_date=date(2023, 1, 26),
        primary_document=doc,
        filing_url=f"https://www.sec.gov/Archives/edgar/data/{cik}/{acc_clean}/{doc}",
    )

def _service(tmpdir: str, html: str = "<html>filing</html>") -> DocumentService:
    mock_provider = MagicMock(spec=DocumentProvider)
    mock_provider.fetch.return_value = html
    return DocumentService(storage=LocalStorageProvider(tmpdir), provider=mock_provider)


# ── AC-1: Documents can be downloaded from SEC ─────────────────────────────────

class TestAC1_DocumentsCanBeDownloaded(unittest.TestCase):
    """
    AC-1: The system must be able to download SEC filing documents.
    Validated by confirming DocumentProvider.fetch is called with the
    correct SEC URL and the returned content is persisted.
    """

    def test_ac1_provider_is_called_with_sec_url(self):
        tmpdir = tempfile.mkdtemp()
        mock_provider = MagicMock(spec=DocumentProvider)
        mock_provider.fetch.return_value = "<html>10-K</html>"
        service = DocumentService(storage=LocalStorageProvider(tmpdir), provider=mock_provider)

        filing = _filing("TSLA", "0001318605-23-000010", "tsla-20221231.htm")
        service.download_filings(COMPANIES["TSLA"], SECFilings("Tesla", "0001318605", [filing]))

        mock_provider.fetch.assert_called_once_with(filing.filing_url)
        self.assertIn("sec.gov", mock_provider.fetch.call_args[0][0])

    def test_ac1_downloaded_content_is_persisted(self):
        tmpdir = tempfile.mkdtemp()
        html_content = "<html><body>Annual Report 2022</body></html>"
        service = _service(tmpdir, html_content)

        filing = _filing("TSLA", "0001318605-23-000010", "tsla-20221231.htm")
        docs = service.download_filings(COMPANIES["TSLA"], SECFilings("Tesla", "0001318605", [filing]))

        stored = Path(docs[0].metadata.file_path).read_text(encoding="utf-8")
        self.assertEqual(stored, html_content)

    def test_ac1_document_provider_exists_and_has_fetch_method(self):
        self.assertTrue(hasattr(DocumentProvider, "fetch"))
        provider = DocumentProvider.__new__(DocumentProvider)
        self.assertTrue(callable(getattr(provider, "fetch", None)))


# ── AC-2: Documents stored locally with metadata ──────────────────────────────

class TestAC2_DocumentsStoredWithMetadata(unittest.TestCase):
    """
    AC-2: Each downloaded document must be stored locally alongside a
    metadata.json file containing all required fields.
    """

    REQUIRED_METADATA_FIELDS = (
        "ticker", "cik", "accession_number", "document_type",
        "source_url", "downloaded_at", "file_path", "file_size_bytes",
    )

    def setUp(self):
        self.tmpdir = tempfile.mkdtemp()
        self.service = _service(self.tmpdir)
        self.filing = _filing("TSLA", "0001318605-23-000010", "tsla-20221231.htm")
        self.service.download_filings(
            COMPANIES["TSLA"],
            SECFilings("Tesla", "0001318605", [self.filing])
        )
        acc_clean = self.filing.accession_number.replace("-", "")
        self.meta_path = Path(self.tmpdir) / "TSLA" / acc_clean / "metadata.json"

    def test_ac2_html_file_exists(self):
        acc_clean = self.filing.accession_number.replace("-", "")
        html_path = Path(self.tmpdir) / "TSLA" / acc_clean / self.filing.primary_document
        self.assertTrue(html_path.exists())

    def test_ac2_metadata_json_exists(self):
        self.assertTrue(self.meta_path.exists())

    def test_ac2_metadata_json_is_valid_json(self):
        data = json.loads(self.meta_path.read_text(encoding="utf-8"))
        self.assertIsInstance(data, dict)

    def test_ac2_all_required_metadata_fields_present(self):
        data = json.loads(self.meta_path.read_text(encoding="utf-8"))
        for field in self.REQUIRED_METADATA_FIELDS:
            self.assertIn(field, data, f"Required metadata field missing: '{field}'")

    def test_ac2_metadata_source_url_is_sec_url(self):
        data = json.loads(self.meta_path.read_text(encoding="utf-8"))
        self.assertIn("sec.gov", data["source_url"])

    def test_ac2_metadata_downloaded_at_is_iso_timestamp(self):
        data = json.loads(self.meta_path.read_text(encoding="utf-8"))
        from datetime import datetime
        # Must parse without error
        dt = datetime.fromisoformat(data["downloaded_at"].replace("Z", "+00:00"))
        self.assertIsNotNone(dt)

    def test_ac2_metadata_file_size_bytes_positive(self):
        data = json.loads(self.meta_path.read_text(encoding="utf-8"))
        self.assertGreater(data["file_size_bytes"], 0)


# ── AC-3: DataAgent returns filing metadata AND document references ────────────

class TestAC3_DataAgentReturnsBothFilingsAndDocuments(unittest.TestCase):
    """
    AC-3: data_agent() must return state with both 'raw_data' (filing metadata)
    and 'documents' (Document objects) populated.
    """

    def _run_data_agent(self, company_name: str) -> dict:
        tmpdir = tempfile.mkdtemp()
        mock_provider = MagicMock(spec=DocumentProvider)
        mock_provider.fetch.return_value = "<html>filing</html>"

        with patch("services.sec_service.EdgarProvider") as MockEdgar, \
             patch("services.document_service.DocumentProvider", return_value=mock_provider), \
             patch("services.document_service.LocalStorageProvider",
                   return_value=LocalStorageProvider(tmpdir)):

            mock_edgar_instance = MagicMock()
            MockEdgar.return_value = mock_edgar_instance
            mock_edgar_instance.fetch.return_value = SECFilings(
                company_name="Tesla, Inc.",
                cik="0001318605",
                filings=[_filing("TSLA", "0001318605-23-000010", "tsla-20221231.htm")],
            )

            from agents.data_agent import data_agent
            return data_agent({"company_name": company_name})

    def test_ac3_state_contains_raw_data_key(self):
        result = self._run_data_agent("tesla")
        self.assertIn("raw_data", result)

    def test_ac3_state_contains_documents_key(self):
        result = self._run_data_agent("tesla")
        self.assertIn("documents", result)

    def test_ac3_raw_data_contains_filings(self):
        result = self._run_data_agent("tesla")
        self.assertIn("filings", result["raw_data"])
        self.assertIsInstance(result["raw_data"]["filings"], SECFilings)

    def test_ac3_raw_data_contains_company(self):
        result = self._run_data_agent("tesla")
        self.assertIn("company", result["raw_data"])
        self.assertIsInstance(result["raw_data"]["company"], Company)

    def test_ac3_documents_is_a_list(self):
        result = self._run_data_agent("tesla")
        self.assertIsInstance(result["documents"], list)

    def test_ac3_documents_are_document_instances(self):
        result = self._run_data_agent("tesla")
        for doc in result["documents"]:
            self.assertIsInstance(doc, Document)


# ── AC-4: No parsing or AI logic in the acquisition layer ─────────────────────

class TestAC4_NoParsingOrAILogic(unittest.TestCase):
    """
    AC-4: DocumentService and DocumentProvider must not import or invoke
    any parsing, NLP, embedding, or AI libraries.
    """

    FORBIDDEN_IMPORTS = (
        "langchain", "langgraph", "openai", "transformers",
        "sentence_transformers", "tiktoken", "bs4", "lxml",
        "nltk", "spacy", "sklearn",
    )

    def _get_source(self, module_path: str) -> str:
        return Path(module_path).read_text(encoding="utf-8")

    def test_ac4_document_service_has_no_ai_imports(self):
        src = self._get_source("services/document_service.py")
        for lib in self.FORBIDDEN_IMPORTS:
            self.assertNotIn(lib, src, f"AI/parsing library '{lib}' found in document_service.py")

    def test_ac4_document_provider_has_no_ai_imports(self):
        src = self._get_source("services/providers/document_provider.py")
        for lib in self.FORBIDDEN_IMPORTS:
            self.assertNotIn(lib, src, f"AI/parsing library '{lib}' found in document_provider.py")

    def test_ac4_storage_provider_has_no_ai_imports(self):
        src = self._get_source("services/providers/storage_provider.py")
        for lib in self.FORBIDDEN_IMPORTS:
            self.assertNotIn(lib, src, f"AI/parsing library '{lib}' found in storage_provider.py")

    def test_ac4_document_model_has_no_ai_imports(self):
        src = self._get_source("models/document.py")
        for lib in self.FORBIDDEN_IMPORTS:
            self.assertNotIn(lib, src, f"AI/parsing library '{lib}' found in models/document.py")

    def test_ac4_document_content_field_is_optional_and_none_by_default(self):
        """Content field exists for Phase 6 but must not be populated in Phase 5."""
        tmpdir = tempfile.mkdtemp()
        docs = _service(tmpdir).download_filings(
            COMPANIES["TSLA"],
            SECFilings("Tesla", "0001318605", [_filing("TSLA", "0001318605-23-000010", "tsla-20221231.htm")])
        )
        self.assertIsNone(docs[0].content, "Document.content must be None in Phase 5 (no parsing yet)")


# ── AC-5: Duplicate downloads are handled ─────────────────────────────────────

class TestAC5_DuplicateDownloadsHandled(unittest.TestCase):
    """
    AC-5: Calling download_filings twice for the same filing must be
    idempotent — no re-download, no error, correct result returned.
    """

    def setUp(self):
        self.tmpdir = tempfile.mkdtemp()
        self.mock_provider = MagicMock(spec=DocumentProvider)
        self.mock_provider.fetch.return_value = "<html>content</html>"
        self.service = DocumentService(
            storage=LocalStorageProvider(self.tmpdir),
            provider=self.mock_provider,
        )
        self.filing = _filing("TSLA", "0001318605-23-000010", "tsla-20221231.htm")
        self.filings = SECFilings("Tesla", "0001318605", [self.filing])

    def test_ac5_provider_called_exactly_once_across_two_runs(self):
        self.service.download_filings(COMPANIES["TSLA"], self.filings)
        self.service.download_filings(COMPANIES["TSLA"], self.filings)
        self.mock_provider.fetch.assert_called_once()

    def test_ac5_second_run_returns_valid_document(self):
        self.service.download_filings(COMPANIES["TSLA"], self.filings)
        docs = self.service.download_filings(COMPANIES["TSLA"], self.filings)
        self.assertEqual(len(docs), 1)
        self.assertIsInstance(docs[0], Document)

    def test_ac5_file_not_overwritten_on_second_run(self):
        self.service.download_filings(COMPANIES["TSLA"], self.filings)
        acc_clean = self.filing.accession_number.replace("-", "")
        html_path = Path(self.tmpdir) / "TSLA" / acc_clean / self.filing.primary_document
        mtime1 = html_path.stat().st_mtime

        self.service.download_filings(COMPANIES["TSLA"], self.filings)
        self.assertEqual(html_path.stat().st_mtime, mtime1)

    def test_ac5_no_exception_raised_on_duplicate(self):
        try:
            self.service.download_filings(COMPANIES["TSLA"], self.filings)
            self.service.download_filings(COMPANIES["TSLA"], self.filings)
        except Exception as exc:
            self.fail(f"Duplicate download raised an exception: {exc}")


# ── AC-6: Storage abstraction (provider pattern, swappable) ───────────────────

class TestAC6_StorageAbstractionExists(unittest.TestCase):
    """
    AC-6: A StorageProvider abstraction must exist so the storage backend
    can be swapped (e.g. local → S3) without changing DocumentService.
    """

    def test_ac6_storage_provider_is_abstract_base(self):
        from abc import ABC
        self.assertTrue(issubclass(StorageProvider, ABC))

    def test_ac6_local_storage_provider_is_concrete_implementation(self):
        self.assertTrue(issubclass(LocalStorageProvider, StorageProvider))

    def test_ac6_document_service_accepts_any_storage_provider(self):
        """DocumentService must accept a custom StorageProvider implementation."""

        class InMemoryStorageProvider(StorageProvider):
            def __init__(self):
                self._store: dict = {}
            def save(self, path: str, content: str) -> int:
                self._store[path] = content
                return len(content.encode())
            def save_json(self, path: str, data: dict) -> None:
                self._store[path] = json.dumps(data)
            def exists(self, path: str) -> bool:
                return path in self._store
            def resolve(self, path: str) -> str:
                return f"memory://{path}"

        storage = InMemoryStorageProvider()
        mock_provider = MagicMock(spec=DocumentProvider)
        mock_provider.fetch.return_value = "<html>in-memory</html>"
        service = DocumentService(storage=storage, provider=mock_provider)

        filing = _filing("TSLA", "0001318605-23-000010", "tsla-20221231.htm")
        docs = service.download_filings(COMPANIES["TSLA"], SECFilings("Tesla", "0001318605", [filing]))

        self.assertEqual(len(docs), 1)
        self.assertIn("TSLA", docs[0].metadata.file_path)

    def test_ac6_storage_provider_has_required_interface(self):
        for method in ("save", "save_json", "exists", "resolve"):
            self.assertTrue(
                hasattr(StorageProvider, method),
                f"StorageProvider missing required method: '{method}'"
            )


# ── AC-7: Typed Document domain objects returned ──────────────────────────────

class TestAC7_TypedDocumentObjectsReturned(unittest.TestCase):
    """
    AC-7: download_filings must return List[Document] — strongly typed
    domain objects, not raw dicts or strings.
    """

    def setUp(self):
        self.tmpdir = tempfile.mkdtemp()
        self.service = _service(self.tmpdir)
        self.filing = _filing("TSLA", "0001318605-23-000010", "tsla-20221231.htm")
        self.docs = self.service.download_filings(
            COMPANIES["TSLA"],
            SECFilings("Tesla", "0001318605", [self.filing])
        )

    def test_ac7_return_type_is_list(self):
        self.assertIsInstance(self.docs, list)

    def test_ac7_each_element_is_document_instance(self):
        for doc in self.docs:
            self.assertIsInstance(doc, Document)

    def test_ac7_document_has_metadata_attribute(self):
        self.assertIsInstance(self.docs[0].metadata, DocumentMetadata)

    def test_ac7_metadata_document_type_is_enum(self):
        self.assertIsInstance(self.docs[0].metadata.document_type, DocumentType)

    def test_ac7_document_is_immutable(self):
        doc = self.docs[0]
        with self.assertRaises(Exception):
            doc.metadata = None  # type: ignore[misc]

    def test_ac7_metadata_is_immutable(self):
        meta = self.docs[0].metadata
        with self.assertRaises(Exception):
            meta.ticker = "AAPL"  # type: ignore[misc]


# ── AC-8: TSLA, AAPL, MSFT all supported ──────────────────────────────────────

class TestAC8_AllThreeCompaniesSupported(unittest.TestCase):
    """
    AC-8: The pipeline must support Tesla, Apple, and Microsoft without
    any company-specific code paths.
    """

    def _download_for(self, ticker: str, accession: str, doc: str) -> list[Document]:
        tmpdir = tempfile.mkdtemp()
        service = _service(tmpdir)
        filing = _filing(ticker, accession, doc)
        company = COMPANIES[ticker]
        return service.download_filings(company, SECFilings(company.company_name, company.cik, [filing]))

    def test_ac8_tsla_supported(self):
        docs = self._download_for("TSLA", "0001318605-23-000010", "tsla-20221231.htm")
        self.assertEqual(len(docs), 1)
        self.assertEqual(docs[0].metadata.ticker, "TSLA")

    def test_ac8_aapl_supported(self):
        docs = self._download_for("AAPL", "0000320193-23-000052", "aapl-20230930.htm")
        self.assertEqual(len(docs), 1)
        self.assertEqual(docs[0].metadata.ticker, "AAPL")

    def test_ac8_msft_supported(self):
        docs = self._download_for("MSFT", "0000789019-23-000010", "msft-20230630.htm")
        self.assertEqual(len(docs), 1)
        self.assertEqual(docs[0].metadata.ticker, "MSFT")

    def test_ac8_all_three_use_same_code_path(self):
        """No ticker-specific branching — same service handles all three."""
        import inspect
        src = Path("services/document_service.py").read_text(encoding="utf-8")
        for ticker in ("TSLA", "AAPL", "MSFT"):
            self.assertNotIn(f'"{ticker}"', src,
                             f"Ticker '{ticker}' hardcoded in document_service.py")

    def test_ac8_company_service_resolves_all_three(self):
        from services.company_service import CompanyService
        for name in ("tesla", "apple", "microsoft"):
            company = CompanyService.resolve(name)
            self.assertIsInstance(company, Company)


if __name__ == "__main__":
    unittest.main(verbosity=2)
