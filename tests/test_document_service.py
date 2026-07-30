import os
import sys
import tempfile
import unittest
from datetime import date
from unittest.mock import MagicMock, patch

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from models.company import Company
from models.document import DocumentType
from models.filing import SECFiling, SECFilings
from services.document_service import DocumentService
from services.providers.storage_provider import LocalStorageProvider

RUN_DOCUMENT_INTEGRATION_TESTS = os.getenv("RUN_DOCUMENT_INTEGRATION_TESTS", "false").lower() == "true"

COMPANIES = {
    "TSLA": Company("Tesla, Inc.", "TSLA", "1318605", "NASDAQ", "Consumer Cyclical", "Auto Manufacturers", "United States"),
    "AAPL": Company("Apple Inc.", "AAPL", "320193", "NASDAQ", "Technology", "Consumer Electronics", "United States"),
    "MSFT": Company("Microsoft Corporation", "MSFT", "789019", "NASDAQ", "Technology", "Software", "United States"),
}

SAMPLE_FILING = SECFiling(
    accession_number="0001318605-23-000010",
    filing_type="10-K",
    filing_date=date(2023, 1, 26),
    primary_document="tsla-20221231.htm",
    filing_url="https://www.sec.gov/Archives/edgar/data/1318605/000131860523000010/tsla-20221231.htm",
)

SAMPLE_FILINGS = SECFilings(
    company_name="Tesla, Inc.",
    cik="0001318605",
    filings=[SAMPLE_FILING],
)


class TestDocumentServiceUnit(unittest.TestCase):
    def setUp(self):
        self.tmpdir = tempfile.mkdtemp()
        self.storage = LocalStorageProvider(self.tmpdir)
        self.mock_provider = MagicMock()
        self.mock_provider.fetch.return_value = "<html><body>10-K content</body></html>"
        self.service = DocumentService(
            storage=self.storage,
            provider=self.mock_provider,
        )
        self.company = COMPANIES["TSLA"]

    def test_download_creates_html_file(self):
        docs = self.service.download_filings(self.company, SAMPLE_FILINGS)

        self.assertEqual(len(docs), 1)
        doc = docs[0]
        self.assertTrue(os.path.exists(doc.metadata.file_path))
        self.assertEqual(doc.metadata.document_type, DocumentType.FILING_10K)
        self.assertEqual(doc.metadata.ticker, "TSLA")
        self.assertEqual(doc.metadata.accession_number, SAMPLE_FILING.accession_number)
        self.assertEqual(doc.metadata.source_url, SAMPLE_FILING.filing_url)
        self.assertGreater(doc.metadata.file_size_bytes, 0)

    def test_metadata_json_is_written(self):
        self.service.download_filings(self.company, SAMPLE_FILINGS)

        accession_clean = SAMPLE_FILING.accession_number.replace("-", "")
        meta_path = os.path.join(self.tmpdir, "TSLA", accession_clean, "metadata.json")
        self.assertTrue(os.path.exists(meta_path))

    def test_duplicate_download_skipped(self):
        self.service.download_filings(self.company, SAMPLE_FILINGS)
        self.service.download_filings(self.company, SAMPLE_FILINGS)

        self.mock_provider.fetch.assert_called_once()

    def test_document_type_other_for_unknown_form(self):
        filing = SECFiling(
            accession_number="0001318605-23-000099",
            filing_type="SC 13G",
            filing_date=date(2023, 2, 1),
            primary_document="sc13g.htm",
            filing_url="https://www.sec.gov/Archives/edgar/data/1318605/000131860523000099/sc13g.htm",
        )
        filings = SECFilings("Tesla, Inc.", "0001318605", [filing])
        docs = self.service.download_filings(self.company, filings)

        self.assertEqual(docs[0].metadata.document_type, DocumentType.OTHER)

    def test_multiple_filings_all_downloaded(self):
        filing_10q = SECFiling(
            accession_number="0001318605-23-000020",
            filing_type="10-Q",
            filing_date=date(2023, 4, 24),
            primary_document="tsla-20230331.htm",
            filing_url="https://www.sec.gov/Archives/edgar/data/1318605/000131860523000020/tsla-20230331.htm",
        )
        filings = SECFilings("Tesla, Inc.", "0001318605", [SAMPLE_FILING, filing_10q])
        docs = self.service.download_filings(self.company, filings)

        self.assertEqual(len(docs), 2)
        types = {d.metadata.document_type for d in docs}
        self.assertIn(DocumentType.FILING_10K, types)
        self.assertIn(DocumentType.FILING_10Q, types)


@unittest.skipUnless(RUN_DOCUMENT_INTEGRATION_TESTS, "Skip live document integration tests by default")
class TestDocumentServiceLive(unittest.TestCase):
    def setUp(self):
        self.tmpdir = tempfile.mkdtemp()
        self.service = DocumentService(storage=LocalStorageProvider(self.tmpdir))

    def _get_latest_10k_filings(self, company: Company) -> SECFilings:
        from services.sec_service import SECService
        filings = SECService.get_filings(company)
        latest = filings.latest_10k
        if not latest:
            self.skipTest(f"No 10-K found for {company.ticker}")
        return SECFilings(filings.company_name, filings.cik, [latest])

    def _assert_document_valid(self, doc, ticker: str):
        self.assertTrue(os.path.exists(doc.metadata.file_path))
        self.assertGreater(doc.metadata.file_size_bytes, 0)
        self.assertEqual(doc.metadata.ticker, ticker)
        self.assertEqual(doc.metadata.document_type, DocumentType.FILING_10K)

    def test_live_tsla(self):
        company = COMPANIES["TSLA"]
        filings = self._get_latest_10k_filings(company)
        docs = self.service.download_filings(company, filings)
        self.assertEqual(len(docs), 1)
        self._assert_document_valid(docs[0], "TSLA")

    def test_live_aapl(self):
        company = COMPANIES["AAPL"]
        filings = self._get_latest_10k_filings(company)
        docs = self.service.download_filings(company, filings)
        self.assertEqual(len(docs), 1)
        self._assert_document_valid(docs[0], "AAPL")

    def test_live_msft(self):
        company = COMPANIES["MSFT"]
        filings = self._get_latest_10k_filings(company)
        docs = self.service.download_filings(company, filings)
        self.assertEqual(len(docs), 1)
        self._assert_document_valid(docs[0], "MSFT")


if __name__ == "__main__":
    unittest.main()
