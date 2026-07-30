"""
LEVEL 1 — UNIT TESTS
Scope : Each class / function in isolation. Zero real I/O.
Doubles: MagicMock for every external dependency.
"""
import json
import os
import sys
import tempfile
import unittest
from datetime import date, datetime, timezone
from pathlib import Path
from unittest.mock import MagicMock, patch

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))

import httpx

from config import AppConfig
from models.company import Company
from models.document import Document, DocumentMetadata, DocumentType
from models.exceptions import DocumentDownloadError, DocumentStorageError
from models.filing import SECFiling, SECFilings
from services.document_service import DocumentService, _resolve_document_type
from services.providers.document_provider import DocumentProvider
from services.providers.storage_provider import LocalStorageProvider

# ── shared fixtures ────────────────────────────────────────────────────────────

TSLA = Company("Tesla, Inc.", "TSLA", "1318605", "NASDAQ",
               "Consumer Cyclical", "Auto Manufacturers", "United States")

FILING_10K = SECFiling(
    accession_number="0001318605-23-000010",
    filing_type="10-K",
    filing_date=date(2023, 1, 26),
    primary_document="tsla-20221231.htm",
    filing_url="https://www.sec.gov/Archives/edgar/data/1318605/000131860523000010/tsla-20221231.htm",
)

FILINGS = SECFilings("Tesla, Inc.", "0001318605", [FILING_10K])


# ── DocumentType model ─────────────────────────────────────────────────────────

class TestDocumentType(unittest.TestCase):

    def test_known_types_resolve_correctly(self):
        self.assertEqual(DocumentType("10-K"), DocumentType.FILING_10K)
        self.assertEqual(DocumentType("10-Q"), DocumentType.FILING_10Q)
        self.assertEqual(DocumentType("8-K"),  DocumentType.FILING_8K)

    def test_str_value_matches_sec_form_name(self):
        self.assertEqual(DocumentType.FILING_10K.value, "10-K")
        self.assertEqual(DocumentType.FILING_10Q.value, "10-Q")
        self.assertEqual(DocumentType.FILING_8K.value,  "8-K")
        self.assertEqual(DocumentType.OTHER.value,      "OTHER")

    def test_is_str_subclass(self):
        self.assertIsInstance(DocumentType.FILING_10K, str)


# ── DocumentMetadata model ─────────────────────────────────────────────────────

class TestDocumentMetadata(unittest.TestCase):

    def _make(self, **overrides):
        defaults = dict(
            ticker="TSLA", cik="1318605",
            accession_number="0001318605-23-000010",
            document_type=DocumentType.FILING_10K,
            source_url="https://example.com/doc.htm",
            downloaded_at=datetime.now(timezone.utc),
            file_path="/tmp/doc.htm",
            file_size_bytes=1024,
        )
        defaults.update(overrides)
        return DocumentMetadata(**defaults)

    def test_is_frozen(self):
        meta = self._make()
        with self.assertRaises(Exception):
            meta.ticker = "AAPL"  # type: ignore[misc]

    def test_all_fields_stored(self):
        meta = self._make()
        self.assertEqual(meta.ticker, "TSLA")
        self.assertEqual(meta.document_type, DocumentType.FILING_10K)
        self.assertEqual(meta.file_size_bytes, 1024)

    def test_document_wraps_metadata(self):
        meta = self._make()
        doc = Document(metadata=meta)
        self.assertIs(doc.metadata, meta)
        self.assertIsNone(doc.content)


# ── _resolve_document_type helper ─────────────────────────────────────────────

class TestResolveDocumentType(unittest.TestCase):

    def test_10k(self):  self.assertEqual(_resolve_document_type("10-K"), DocumentType.FILING_10K)
    def test_10q(self):  self.assertEqual(_resolve_document_type("10-Q"), DocumentType.FILING_10Q)
    def test_8k(self):   self.assertEqual(_resolve_document_type("8-K"),  DocumentType.FILING_8K)
    def test_unknown(self): self.assertEqual(_resolve_document_type("SC 13G"), DocumentType.OTHER)
    def test_empty(self):   self.assertEqual(_resolve_document_type(""),        DocumentType.OTHER)


# ── LocalStorageProvider ───────────────────────────────────────────────────────

class TestLocalStorageProvider(unittest.TestCase):

    def setUp(self):
        self.tmpdir = tempfile.mkdtemp()
        self.storage = LocalStorageProvider(self.tmpdir)

    def test_save_writes_content_and_returns_size(self):
        content = "<html>hello</html>"
        size = self.storage.save("TSLA/abc/doc.htm", content)
        full = Path(self.tmpdir) / "TSLA" / "abc" / "doc.htm"
        self.assertTrue(full.exists())
        self.assertEqual(full.read_text(encoding="utf-8"), content)
        self.assertGreater(size, 0)

    def test_save_creates_nested_directories(self):
        self.storage.save("A/B/C/D/file.htm", "x")
        self.assertTrue((Path(self.tmpdir) / "A" / "B" / "C" / "D" / "file.htm").exists())

    def test_save_json_writes_valid_json(self):
        data = {"ticker": "TSLA", "size": 42}
        self.storage.save_json("TSLA/abc/metadata.json", data)
        full = Path(self.tmpdir) / "TSLA" / "abc" / "metadata.json"
        loaded = json.loads(full.read_text(encoding="utf-8"))
        self.assertEqual(loaded["ticker"], "TSLA")
        self.assertEqual(loaded["size"], 42)

    def test_exists_false_before_save(self):
        self.assertFalse(self.storage.exists("TSLA/abc/doc.htm"))

    def test_exists_true_after_save(self):
        self.storage.save("TSLA/abc/doc.htm", "content")
        self.assertTrue(self.storage.exists("TSLA/abc/doc.htm"))

    def test_resolve_returns_absolute_path(self):
        resolved = self.storage.resolve("TSLA/abc/doc.htm")
        self.assertTrue(os.path.isabs(resolved))
        self.assertIn("TSLA", resolved)

    def test_save_raises_storage_error_on_bad_path(self):
        bad_storage = LocalStorageProvider("\x00invalid")
        with self.assertRaises((DocumentStorageError, ValueError, OSError)):
            bad_storage.save("file.htm", "content")


# ── DocumentProvider ───────────────────────────────────────────────────────────

class TestDocumentProvider(unittest.TestCase):

    def setUp(self):
        self.config = AppConfig()
        self.mock_http = MagicMock()
        self.provider = DocumentProvider(config=self.config, http_client=self.mock_http)

    def _mock_response(self, text="<html/>", status=200):
        resp = MagicMock()
        resp.text = text
        resp.status_code = status
        resp.raise_for_status = MagicMock()
        return resp

    def test_fetch_returns_html_on_success(self):
        self.mock_http.client.get.return_value = self._mock_response("<html>ok</html>")
        result = self.provider.fetch("https://example.com/doc.htm")
        self.assertEqual(result, "<html>ok</html>")

    def test_fetch_passes_correct_url(self):
        self.mock_http.client.get.return_value = self._mock_response()
        url = "https://www.sec.gov/Archives/edgar/data/1318605/doc.htm"
        self.provider.fetch(url)
        call_args = self.mock_http.client.get.call_args
        self.assertEqual(call_args[0][0], url)

    def test_fetch_raises_download_error_after_all_retries_http(self):
        err_response = MagicMock()
        err_response.status_code = 503
        http_err = httpx.HTTPStatusError("503", request=MagicMock(), response=err_response)
        self.mock_http.client.get.side_effect = http_err
        with self.assertRaises(DocumentDownloadError):
            self.provider.fetch("https://example.com/doc.htm")

    def test_fetch_raises_download_error_after_all_retries_network(self):
        self.mock_http.client.get.side_effect = httpx.ConnectError("timeout")
        with self.assertRaises(DocumentDownloadError):
            self.provider.fetch("https://example.com/doc.htm")

    def test_fetch_retries_before_raising(self):
        err_response = MagicMock()
        err_response.status_code = 500
        http_err = httpx.HTTPStatusError("500", request=MagicMock(), response=err_response)
        self.mock_http.client.get.side_effect = http_err
        with self.assertRaises(DocumentDownloadError):
            self.provider.fetch("https://example.com/doc.htm")
        # Called once per retry attempt (default http_retries = 3)
        self.assertEqual(self.mock_http.client.get.call_count, AppConfig().http_retries)


# ── DocumentService (pure unit — both provider and storage mocked) ─────────────

class TestDocumentServiceUnit(unittest.TestCase):

    def setUp(self):
        self.tmpdir = tempfile.mkdtemp()
        self.mock_provider = MagicMock()
        self.mock_provider.fetch.return_value = "<html>10-K</html>"
        self.storage = LocalStorageProvider(self.tmpdir)
        self.service = DocumentService(storage=self.storage, provider=self.mock_provider)

    def test_returns_list_of_documents(self):
        docs = self.service.download_filings(TSLA, FILINGS)
        self.assertIsInstance(docs, list)
        self.assertEqual(len(docs), 1)
        self.assertIsInstance(docs[0], Document)

    def test_document_metadata_ticker_uppercased(self):
        company_lower = Company("Tesla, Inc.", "tsla", "1318605", "NASDAQ",
                                "Consumer Cyclical", "Auto Manufacturers", "United States")
        docs = self.service.download_filings(company_lower, FILINGS)
        self.assertEqual(docs[0].metadata.ticker, "TSLA")

    def test_document_metadata_source_url_matches_filing(self):
        docs = self.service.download_filings(TSLA, FILINGS)
        self.assertEqual(docs[0].metadata.source_url, FILING_10K.filing_url)

    def test_document_metadata_accession_number_preserved(self):
        docs = self.service.download_filings(TSLA, FILINGS)
        self.assertEqual(docs[0].metadata.accession_number, FILING_10K.accession_number)

    def test_html_file_exists_on_disk(self):
        docs = self.service.download_filings(TSLA, FILINGS)
        self.assertTrue(os.path.exists(docs[0].metadata.file_path))

    def test_file_size_bytes_positive(self):
        docs = self.service.download_filings(TSLA, FILINGS)
        self.assertGreater(docs[0].metadata.file_size_bytes, 0)

    def test_metadata_json_written(self):
        self.service.download_filings(TSLA, FILINGS)
        accession_clean = FILING_10K.accession_number.replace("-", "")
        meta_path = Path(self.tmpdir) / "TSLA" / accession_clean / "metadata.json"
        self.assertTrue(meta_path.exists())

    def test_metadata_json_content_correct(self):
        self.service.download_filings(TSLA, FILINGS)
        accession_clean = FILING_10K.accession_number.replace("-", "")
        meta_path = Path(self.tmpdir) / "TSLA" / accession_clean / "metadata.json"
        data = json.loads(meta_path.read_text(encoding="utf-8"))
        self.assertEqual(data["ticker"], "TSLA")
        self.assertEqual(data["document_type"], "10-K")
        self.assertEqual(data["source_url"], FILING_10K.filing_url)
        self.assertIn("downloaded_at", data)
        self.assertIn("file_path", data)
        self.assertGreater(data["file_size_bytes"], 0)

    def test_duplicate_skips_provider_call(self):
        self.service.download_filings(TSLA, FILINGS)
        self.service.download_filings(TSLA, FILINGS)
        self.mock_provider.fetch.assert_called_once()

    def test_duplicate_still_returns_document(self):
        self.service.download_filings(TSLA, FILINGS)
        docs = self.service.download_filings(TSLA, FILINGS)
        self.assertEqual(len(docs), 1)

    def test_empty_filings_returns_empty_list(self):
        empty = SECFilings("Tesla, Inc.", "0001318605", [])
        docs = self.service.download_filings(TSLA, empty)
        self.assertEqual(docs, [])

    def test_multiple_filings_all_returned(self):
        filing_10q = SECFiling(
            accession_number="0001318605-23-000020",
            filing_type="10-Q",
            filing_date=date(2023, 4, 24),
            primary_document="tsla-20230331.htm",
            filing_url="https://www.sec.gov/Archives/edgar/data/1318605/000131860523000020/tsla-20230331.htm",
        )
        filings = SECFilings("Tesla, Inc.", "0001318605", [FILING_10K, filing_10q])
        docs = self.service.download_filings(TSLA, filings)
        self.assertEqual(len(docs), 2)

    def test_unknown_form_type_maps_to_other(self):
        filing = SECFiling(
            accession_number="0001318605-23-000099",
            filing_type="SC 13G",
            filing_date=date(2023, 2, 1),
            primary_document="sc13g.htm",
            filing_url="https://www.sec.gov/Archives/edgar/data/1318605/000131860523000099/sc13g.htm",
        )
        docs = self.service.download_filings(TSLA, SECFilings("Tesla", "0001318605", [filing]))
        self.assertEqual(docs[0].metadata.document_type, DocumentType.OTHER)

    def test_downloaded_at_is_utc_aware(self):
        docs = self.service.download_filings(TSLA, FILINGS)
        self.assertIsNotNone(docs[0].metadata.downloaded_at.tzinfo)


if __name__ == "__main__":
    unittest.main(verbosity=2)
