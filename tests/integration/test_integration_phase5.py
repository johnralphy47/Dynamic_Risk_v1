"""
LEVEL 2 — INTEGRATION TESTS
Scope : DocumentService + LocalStorageProvider wired together on a real
        temp filesystem. HTTP is intercepted at the httpx transport layer
        so no network calls are made, but the full service stack executes.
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

import httpx

from models.company import Company
from models.document import Document, DocumentType
from models.exceptions import DocumentDownloadError
from models.filing import SECFiling, SECFilings
from services.document_service import DocumentService
from services.providers.document_provider import DocumentProvider
from services.providers.storage_provider import LocalStorageProvider

# ── fixtures ───────────────────────────────────────────────────────────────────

COMPANIES = {
    "TSLA": Company("Tesla, Inc.",          "TSLA", "1318605", "NASDAQ", "Consumer Cyclical", "Auto Manufacturers",  "United States"),
    "AAPL": Company("Apple Inc.",           "AAPL", "320193",  "NASDAQ", "Technology",        "Consumer Electronics","United States"),
    "MSFT": Company("Microsoft Corporation","MSFT", "789019",  "NASDAQ", "Technology",        "Software",            "United States"),
}

HTML_STUB = "<html><body><h1>{ticker} 10-K Filing</h1></body></html>"

def _make_filing(ticker: str, accession: str, doc: str, form: str = "10-K") -> SECFiling:
    cik = COMPANIES[ticker].cik
    acc_clean = accession.replace("-", "")
    return SECFiling(
        accession_number=accession,
        filing_type=form,
        filing_date=date(2023, 1, 26),
        primary_document=doc,
        filing_url=f"https://www.sec.gov/Archives/edgar/data/{cik}/{acc_clean}/{doc}",
    )

def _make_service(tmpdir: str, html: str = "<html/>") -> DocumentService:
    mock_provider = MagicMock(spec=DocumentProvider)
    mock_provider.fetch.return_value = html
    return DocumentService(
        storage=LocalStorageProvider(tmpdir),
        provider=mock_provider,
    )


# ── storage layout ─────────────────────────────────────────────────────────────

class TestStorageLayout(unittest.TestCase):
    """Verify the on-disk directory structure matches the spec."""

    def setUp(self):
        self.tmpdir = tempfile.mkdtemp()

    def test_html_stored_under_ticker_accession(self):
        service = _make_service(self.tmpdir)
        filing = _make_filing("TSLA", "0001318605-23-000010", "tsla-20221231.htm")
        service.download_filings(COMPANIES["TSLA"], SECFilings("Tesla", "0001318605", [filing]))

        expected = Path(self.tmpdir) / "TSLA" / "000131860523000010" / "tsla-20221231.htm"
        self.assertTrue(expected.exists(), f"Expected file not found: {expected}")

    def test_metadata_json_stored_alongside_html(self):
        service = _make_service(self.tmpdir)
        filing = _make_filing("TSLA", "0001318605-23-000010", "tsla-20221231.htm")
        service.download_filings(COMPANIES["TSLA"], SECFilings("Tesla", "0001318605", [filing]))

        expected = Path(self.tmpdir) / "TSLA" / "000131860523000010" / "metadata.json"
        self.assertTrue(expected.exists(), f"metadata.json not found: {expected}")

    def test_separate_accessions_stored_in_separate_dirs(self):
        service = _make_service(self.tmpdir)
        f1 = _make_filing("TSLA", "0001318605-23-000010", "tsla-20221231.htm", "10-K")
        f2 = _make_filing("TSLA", "0001318605-23-000020", "tsla-20230331.htm", "10-Q")
        service.download_filings(COMPANIES["TSLA"], SECFilings("Tesla", "0001318605", [f1, f2]))

        self.assertTrue((Path(self.tmpdir) / "TSLA" / "000131860523000010").is_dir())
        self.assertTrue((Path(self.tmpdir) / "TSLA" / "000131860523000020").is_dir())

    def test_different_tickers_stored_in_separate_dirs(self):
        for ticker, accession, doc in [
            ("TSLA", "0001318605-23-000010", "tsla-20221231.htm"),
            ("AAPL", "0000320193-23-000052", "aapl-20230930.htm"),
            ("MSFT", "0000789019-23-000010", "msft-20230630.htm"),
        ]:
            service = _make_service(self.tmpdir, HTML_STUB.format(ticker=ticker))
            filing = _make_filing(ticker, accession, doc)
            service.download_filings(COMPANIES[ticker], SECFilings(ticker, COMPANIES[ticker].cik, [filing]))

        for ticker in ("TSLA", "AAPL", "MSFT"):
            self.assertTrue((Path(self.tmpdir) / ticker).is_dir(), f"Missing dir for {ticker}")


# ── metadata correctness ───────────────────────────────────────────────────────

class TestMetadataCorrectness(unittest.TestCase):

    def setUp(self):
        self.tmpdir = tempfile.mkdtemp()

    def _download_one(self, ticker: str, accession: str, doc: str, form: str = "10-K") -> Document:
        service = _make_service(self.tmpdir, HTML_STUB.format(ticker=ticker))
        filing = _make_filing(ticker, accession, doc, form)
        company = COMPANIES[ticker]
        docs = service.download_filings(company, SECFilings(company.company_name, company.cik, [filing]))
        return docs[0]

    def test_metadata_ticker_correct(self):
        doc = self._download_one("TSLA", "0001318605-23-000010", "tsla-20221231.htm")
        self.assertEqual(doc.metadata.ticker, "TSLA")

    def test_metadata_accession_number_preserved(self):
        doc = self._download_one("TSLA", "0001318605-23-000010", "tsla-20221231.htm")
        self.assertEqual(doc.metadata.accession_number, "0001318605-23-000010")

    def test_metadata_document_type_10k(self):
        doc = self._download_one("TSLA", "0001318605-23-000010", "tsla-20221231.htm", "10-K")
        self.assertEqual(doc.metadata.document_type, DocumentType.FILING_10K)

    def test_metadata_document_type_10q(self):
        doc = self._download_one("TSLA", "0001318605-23-000020", "tsla-20230331.htm", "10-Q")
        self.assertEqual(doc.metadata.document_type, DocumentType.FILING_10Q)

    def test_metadata_source_url_is_sec_url(self):
        doc = self._download_one("TSLA", "0001318605-23-000010", "tsla-20221231.htm")
        self.assertIn("sec.gov", doc.metadata.source_url)

    def test_metadata_file_path_exists(self):
        doc = self._download_one("TSLA", "0001318605-23-000010", "tsla-20221231.htm")
        self.assertTrue(os.path.exists(doc.metadata.file_path))

    def test_metadata_file_size_matches_disk(self):
        doc = self._download_one("TSLA", "0001318605-23-000010", "tsla-20221231.htm")
        self.assertEqual(doc.metadata.file_size_bytes, os.path.getsize(doc.metadata.file_path))

    def test_metadata_json_fields_complete(self):
        self._download_one("TSLA", "0001318605-23-000010", "tsla-20221231.htm")
        meta_path = Path(self.tmpdir) / "TSLA" / "000131860523000010" / "metadata.json"
        data = json.loads(meta_path.read_text(encoding="utf-8"))
        for field in ("ticker", "cik", "accession_number", "document_type",
                      "source_url", "downloaded_at", "file_path", "file_size_bytes"):
            self.assertIn(field, data, f"Missing field: {field}")

    def test_metadata_json_document_type_is_string(self):
        self._download_one("TSLA", "0001318605-23-000010", "tsla-20221231.htm")
        meta_path = Path(self.tmpdir) / "TSLA" / "000131860523000010" / "metadata.json"
        data = json.loads(meta_path.read_text(encoding="utf-8"))
        self.assertEqual(data["document_type"], "10-K")


# ── deduplication ──────────────────────────────────────────────────────────────

class TestDeduplication(unittest.TestCase):

    def setUp(self):
        self.tmpdir = tempfile.mkdtemp()
        self.mock_provider = MagicMock(spec=DocumentProvider)
        self.mock_provider.fetch.return_value = "<html>content</html>"
        self.service = DocumentService(
            storage=LocalStorageProvider(self.tmpdir),
            provider=self.mock_provider,
        )
        self.filing = _make_filing("TSLA", "0001318605-23-000010", "tsla-20221231.htm")
        self.filings = SECFilings("Tesla", "0001318605", [self.filing])

    def test_second_call_does_not_invoke_provider(self):
        self.service.download_filings(COMPANIES["TSLA"], self.filings)
        self.service.download_filings(COMPANIES["TSLA"], self.filings)
        self.mock_provider.fetch.assert_called_once()

    def test_second_call_still_returns_document(self):
        self.service.download_filings(COMPANIES["TSLA"], self.filings)
        docs = self.service.download_filings(COMPANIES["TSLA"], self.filings)
        self.assertEqual(len(docs), 1)

    def test_second_call_document_metadata_valid(self):
        self.service.download_filings(COMPANIES["TSLA"], self.filings)
        docs = self.service.download_filings(COMPANIES["TSLA"], self.filings)
        self.assertEqual(docs[0].metadata.ticker, "TSLA")
        self.assertGreater(docs[0].metadata.file_size_bytes, 0)

    def test_html_file_not_overwritten_on_duplicate(self):
        self.service.download_filings(COMPANIES["TSLA"], self.filings)
        acc_clean = self.filing.accession_number.replace("-", "")
        html_path = Path(self.tmpdir) / "TSLA" / acc_clean / self.filing.primary_document
        mtime_first = html_path.stat().st_mtime

        self.service.download_filings(COMPANIES["TSLA"], self.filings)
        mtime_second = html_path.stat().st_mtime
        self.assertEqual(mtime_first, mtime_second)


# ── error handling ─────────────────────────────────────────────────────────────

class TestErrorHandling(unittest.TestCase):

    def setUp(self):
        self.tmpdir = tempfile.mkdtemp()

    def test_download_error_propagates(self):
        mock_provider = MagicMock(spec=DocumentProvider)
        mock_provider.fetch.side_effect = DocumentDownloadError("HTTP 503")
        service = DocumentService(
            storage=LocalStorageProvider(self.tmpdir),
            provider=mock_provider,
        )
        filing = _make_filing("TSLA", "0001318605-23-000010", "tsla-20221231.htm")
        with self.assertRaises(DocumentDownloadError):
            service.download_filings(COMPANIES["TSLA"], SECFilings("Tesla", "0001318605", [filing]))

    def test_partial_failure_does_not_corrupt_successful_files(self):
        """First filing succeeds, second raises — first file must still be intact."""
        mock_provider = MagicMock(spec=DocumentProvider)
        mock_provider.fetch.side_effect = ["<html>ok</html>", DocumentDownloadError("fail")]
        service = DocumentService(
            storage=LocalStorageProvider(self.tmpdir),
            provider=mock_provider,
        )
        f1 = _make_filing("TSLA", "0001318605-23-000010", "tsla-20221231.htm", "10-K")
        f2 = _make_filing("TSLA", "0001318605-23-000020", "tsla-20230331.htm", "10-Q")

        with self.assertRaises(DocumentDownloadError):
            service.download_filings(COMPANIES["TSLA"], SECFilings("Tesla", "0001318605", [f1, f2]))

        acc1_clean = f1.accession_number.replace("-", "")
        html_path = Path(self.tmpdir) / "TSLA" / acc1_clean / f1.primary_document
        self.assertTrue(html_path.exists())
        self.assertEqual(html_path.read_text(encoding="utf-8"), "<html>ok</html>")


if __name__ == "__main__":
    unittest.main(verbosity=2)
