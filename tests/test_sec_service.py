import os
import sys
import unittest
from unittest.mock import patch

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from models.company import Company
from services.providers.sec_provider import EdgarProvider
from services.sec_service import SECService

RUN_SEC_INTEGRATION_TESTS = os.getenv("RUN_SEC_INTEGRATION_TESTS", "false").lower() == "true"


class TestSECIntegration(unittest.TestCase):
    def setUp(self):
        self.company = Company(
            company_name="Apple Inc.",
            ticker="AAPL",
            cik="320193",
            exchange="NASDAQ",
            sector="Technology",
            industry="Consumer Electronics",
            country="United States",
        )

        self.submissions_response = {
            "filings": {
                "recent": {
                    "accessionNumber": ["0000320193-23-000052"],
                    "filingDate": ["2023-10-27"],
                    "form": ["10-K"],
                    "primaryDocument": ["aapl-20230930x10k.htm"],
                    "primaryDocDescription": ["Form 10-K"],
                    "reportDate": ["2023-09-30"],
                }
            }
        }

    @patch("services.providers.sec_provider.HttpClient.get_json")
    def test_edgar_provider_fetch_returns_filings(self, mock_get_json):
        mock_get_json.return_value = self.submissions_response

        provider = EdgarProvider()
        filings = provider.fetch(self.company)

        self.assertEqual(filings.company_name, self.company.company_name)
        self.assertEqual(filings.cik, "0000320193")
        self.assertEqual(len(filings.filings), 1)

        filing = filings.filings[0]
        self.assertEqual(filing.filing_type, "10-K")
        self.assertEqual(filing.primary_document, "aapl-20230930x10k.htm")
        self.assertEqual(
            filing.filing_url,
            "https://www.sec.gov/Archives/edgar/data/320193/000032019323000052/aapl-20230930x10k.htm",
        )
        self.assertEqual(filings.latest_10k, filing)
        self.assertIsNone(filings.latest_10q)
        self.assertIsNone(filings.latest_8k)

    @patch("services.providers.sec_provider.HttpClient.get_json")
    def test_sec_service_get_filings_delegates_to_provider(self, mock_get_json):
        mock_get_json.return_value = self.submissions_response

        filings = SECService.get_filings(self.company)

        self.assertEqual(filings.company_name, self.company.company_name)
        self.assertEqual(filings.cik, "0000320193")
        self.assertEqual(filings.latest_10k.filing_type, "10-K")


@unittest.skipUnless(RUN_SEC_INTEGRATION_TESTS, "Skip live SEC integration tests by default")
class TestSECIntegrationLive(unittest.TestCase):
    def setUp(self):
        self.company = Company(
            company_name="Apple Inc.",
            ticker="AAPL",
            cik="320193",
            exchange="NASDAQ",
            sector="Technology",
            industry="Consumer Electronics",
            country="United States",
        )

    def test_live_edgar_provider_fetch(self):
        provider = EdgarProvider()
        filings = provider.fetch(self.company)

        self.assertGreater(len(filings.filings), 0)
        self.assertIsNotNone(filings.latest_10k)
        self.assertEqual(filings.cik, "0000320193")


if __name__ == "__main__":
    unittest.main()
