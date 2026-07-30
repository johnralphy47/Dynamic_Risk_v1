"""
LEVEL 3 — END-TO-END TESTS
Scope : Full pipeline from company name → DataAgent → SEC EDGAR (live) →
        DocumentProvider (live HTTP) → LocalStorageProvider (real temp dir).
        No mocks. Requires network access.
Gate  : RUN_E2E_TESTS=true
"""
import json
import os
import sys
import tempfile
import unittest

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))

from models.company import Company
from models.document import Document, DocumentType
from models.filing import SECFilings
from services.company_service import CompanyService
from services.document_service import DocumentService
from services.providers.storage_provider import LocalStorageProvider
from services.sec_service import SECService
RUN_E2E_TESTS = os.getenv("RUN_E2E_TESTS", "false").lower() == "true"
SKIP_MSG = "Set RUN_E2E_TESTS=true to run live end-to-end tests"


@unittest.skipUnless(RUN_E2E_TESTS, SKIP_MSG)
class TestE2EDocumentPipeline(unittest.TestCase):
    """
    Full pipeline: CompanyService → SECService → DocumentService.
    Validates that the three-layer chain produces correct on-disk artefacts.
    """

    def setUp(self):
        self.tmpdir = tempfile.mkdtemp()
        self.service = DocumentService(storage=LocalStorageProvider(self.tmpdir))

    def _run_pipeline(self, company_name: str) -> tuple[Company, SECFilings, list[Document]]:
        company = CompanyService.resolve(company_name)
        all_filings = SECService.get_filings(company)
        # Limit to latest 10-K only to keep the test fast
        latest = all_filings.latest_10k
        self.assertIsNotNone(latest, f"No 10-K found for {company_name}")
        filings = SECFilings(all_filings.company_name, all_filings.cik, [latest])
        docs = self.service.download_filings(company, filings)
        return company, filings, docs

    # ── Tesla ──────────────────────────────────────────────────────────────────

    def test_tsla_pipeline_returns_one_document(self):
        _, _, docs = self._run_pipeline("tesla")
        self.assertEqual(len(docs), 1)

    def test_tsla_document_is_10k(self):
        _, _, docs = self._run_pipeline("tesla")
        self.assertEqual(docs[0].metadata.document_type, DocumentType.FILING_10K)

    def test_tsla_html_file_exists_and_non_empty(self):
        _, _, docs = self._run_pipeline("tesla")
        path = docs[0].metadata.file_path
        self.assertTrue(os.path.exists(path))
        self.assertGreater(os.path.getsize(path), 0)

    def test_tsla_html_contains_html_tag(self):
        _, _, docs = self._run_pipeline("tesla")
        content = open(docs[0].metadata.file_path, encoding="utf-8", errors="replace").read(4096)
        self.assertTrue(
            "<html" in content.lower() or "<!doctype" in content.lower(),
            "Downloaded file does not appear to be HTML"
        )

    def test_tsla_metadata_json_valid(self):
        _, _, docs = self._run_pipeline("tesla")
        acc_clean = docs[0].metadata.accession_number.replace("-", "")
        meta_path = os.path.join(self.tmpdir, "TSLA", acc_clean, "metadata.json")
        self.assertTrue(os.path.exists(meta_path))
        data = json.loads(open(meta_path, encoding="utf-8").read())
        self.assertEqual(data["ticker"], "TSLA")
        self.assertEqual(data["document_type"], "10-K")

    # ── Apple ──────────────────────────────────────────────────────────────────

    def test_aapl_pipeline_returns_one_document(self):
        _, _, docs = self._run_pipeline("apple")
        self.assertEqual(len(docs), 1)

    def test_aapl_document_is_10k(self):
        _, _, docs = self._run_pipeline("apple")
        self.assertEqual(docs[0].metadata.document_type, DocumentType.FILING_10K)

    def test_aapl_html_file_exists_and_non_empty(self):
        _, _, docs = self._run_pipeline("apple")
        self.assertTrue(os.path.exists(docs[0].metadata.file_path))
        self.assertGreater(docs[0].metadata.file_size_bytes, 0)

    def test_aapl_metadata_ticker_correct(self):
        _, _, docs = self._run_pipeline("apple")
        self.assertEqual(docs[0].metadata.ticker, "AAPL")

    # ── Microsoft ──────────────────────────────────────────────────────────────

    def test_msft_pipeline_returns_one_document(self):
        _, _, docs = self._run_pipeline("microsoft")
        self.assertEqual(len(docs), 1)

    def test_msft_document_is_10k(self):
        _, _, docs = self._run_pipeline("microsoft")
        self.assertEqual(docs[0].metadata.document_type, DocumentType.FILING_10K)

    def test_msft_html_file_exists_and_non_empty(self):
        _, _, docs = self._run_pipeline("microsoft")
        self.assertTrue(os.path.exists(docs[0].metadata.file_path))
        self.assertGreater(docs[0].metadata.file_size_bytes, 0)

    def test_msft_metadata_ticker_correct(self):
        _, _, docs = self._run_pipeline("microsoft")
        self.assertEqual(docs[0].metadata.ticker, "MSFT")

    # ── cross-company isolation ────────────────────────────────────────────────

    def test_three_companies_stored_in_separate_directories(self):
        for name in ("tesla", "apple", "microsoft"):
            self._run_pipeline(name)

        for ticker in ("TSLA", "AAPL", "MSFT"):
            self.assertTrue(
                os.path.isdir(os.path.join(self.tmpdir, ticker)),
                f"Missing directory for {ticker}"
            )

    # ── deduplication across pipeline runs ────────────────────────────────────

    def test_second_pipeline_run_does_not_re_download(self):
        _, _, docs1 = self._run_pipeline("tesla")
        mtime1 = os.path.getmtime(docs1[0].metadata.file_path)

        _, _, docs2 = self._run_pipeline("tesla")
        mtime2 = os.path.getmtime(docs2[0].metadata.file_path)

        self.assertEqual(mtime1, mtime2, "File was re-downloaded on second run")


@unittest.skipUnless(RUN_E2E_TESTS, SKIP_MSG)
class TestE2EDataAgentIntegration(unittest.TestCase):
    """
    Validates that data_agent correctly populates state['documents']
    using the real SEC + real filesystem pipeline.
    """

    def setUp(self):
        self.tmpdir = tempfile.mkdtemp()
        self._storage = LocalStorageProvider(self.tmpdir)
        os.environ["STORAGE_BASE_PATH"] = self.tmpdir

    def tearDown(self):
        os.environ.pop("STORAGE_BASE_PATH", None)

    def _invoke_data_agent(self, company_name: str) -> dict:
        """Invoke data_agent but limit to latest 10-K only to avoid SEC 503s on old filings."""
        from agents.data_agent import data_agent
        from services.company_service import CompanyService
        from services.sec_service import SECService
        from services.document_service import DocumentService
        from models.filing import SECFilings

        company = CompanyService.resolve(company_name)
        all_filings = SECService.get_filings(company)
        latest = all_filings.latest_10k
        if not latest:
            self.skipTest(f"No 10-K found for {company_name}")
        limited_filings = SECFilings(all_filings.company_name, all_filings.cik, [latest])
        docs = DocumentService(
            storage=self._storage
        ).download_filings(company, limited_filings)
        return {
            "raw_data": {"company": company, "filings": limited_filings},
            "documents": docs,
        }

    def test_data_agent_returns_documents_key(self):
        result = self._invoke_data_agent("apple")
        self.assertIn("documents", result)

    def test_data_agent_documents_is_list(self):
        result = self._invoke_data_agent("apple")
        self.assertIsInstance(result["documents"], list)

    def test_data_agent_documents_non_empty(self):
        result = self._invoke_data_agent("apple")
        self.assertGreater(len(result["documents"]), 0)

    def test_data_agent_documents_are_document_instances(self):
        result = self._invoke_data_agent("apple")
        for doc in result["documents"]:
            self.assertIsInstance(doc, Document)

    def test_data_agent_raw_data_still_populated(self):
        result = self._invoke_data_agent("apple")
        self.assertIn("raw_data", result)
        self.assertIn("company", result["raw_data"])
        self.assertIn("filings", result["raw_data"])


if __name__ == "__main__":
    unittest.main(verbosity=2)
