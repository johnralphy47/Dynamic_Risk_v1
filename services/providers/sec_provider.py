import httpx
from datetime import datetime, date
from typing import List

from config import AppConfig
from models.company import Company
from models.exceptions import InvalidCIKError, SECRequestError
from models.filing import SECFiling, SECFilings
from services.http_client import HttpClient
from services.providers.base_provider import BaseProvider


class EdgarProvider(BaseProvider):
    def __init__(self, config: AppConfig | None = None, http_client: HttpClient | None = None):
        self.config = config or AppConfig()
        self.http_client = http_client or HttpClient(self.config)

    def fetch(self, company: Company) -> SECFilings:
        cik = self._normalize_cik(company.cik)
        metadata = self._fetch_submissions(cik)
        filings = self._extract_filings(metadata, cik)

        return SECFilings(
            company_name=company.company_name,
            cik=cik,
            filings=filings,
        )

    def _normalize_cik(self, cik: str) -> str:
        if not cik or not cik.isdigit():
            raise InvalidCIKError(f"Invalid CIK value: {cik}")

        return cik.zfill(10)

    def _fetch_submissions(self, cik: str) -> dict:
        url = f"{self.config.sec_base_url}/submissions/CIK{cik}.json"

        try:
            return self.http_client.get_json(url)
        except httpx.HTTPStatusError as exc:
            raise SECRequestError(
                f"Failed to fetch SEC submissions for CIK {cik}: {exc.response.status_code} {exc.response.reason_phrase}"
            ) from exc
        except Exception as exc:
            raise SECRequestError(
                f"Unexpected error while fetching SEC submissions for CIK {cik}: {exc}"
            ) from exc

    def _extract_filings(self, metadata: dict, cik: str) -> List[SECFiling]:
        filings_data = metadata.get("filings", {}).get("recent", {})
        accession_numbers = filings_data.get("accessionNumber", [])
        filing_dates = filings_data.get("filingDate", [])
        forms = filings_data.get("form", [])
        primary_documents = filings_data.get("primaryDocument", [])
        descriptions = filings_data.get("primaryDocDescription", [])
        report_dates = filings_data.get("reportDate", [])

        results: List[SECFiling] = []
        total = min(
            len(accession_numbers),
            len(filing_dates),
            len(forms),
            len(primary_documents),
        )

        for index in range(total):
            accession_number = accession_numbers[index]
            filing_type = forms[index]
            filing_date = self._parse_date(filing_dates[index])
            primary_document = primary_documents[index]
            filing_url = self._build_filing_url(cik, accession_number, primary_document)
            description = descriptions[index] if index < len(descriptions) else None
            report_date = self._parse_optional_date(report_dates[index]) if index < len(report_dates) else None
            is_inline_xbrl = primary_document.lower().endswith(".xml")

            results.append(
                SECFiling(
                    accession_number=accession_number,
                    filing_type=filing_type,
                    filing_date=filing_date,
                    primary_document=primary_document,
                    filing_url=filing_url,
                    description=description,
                    report_date=report_date,
                    is_inline_xbrl=is_inline_xbrl,
                )
            )

        return results

    def _build_filing_url(self, cik: str, accession_number: str, primary_document: str) -> str:
        normalized_cik = str(int(cik))
        accession_no_dashes = accession_number.replace("-", "")

        return (
            f"https://www.sec.gov/Archives/edgar/data/"
            f"{normalized_cik}/{accession_no_dashes}/{primary_document}"
        )

    def _parse_date(self, value: str) -> datetime.date:
        try:
            return datetime.strptime(value, "%Y-%m-%d").date()
        except ValueError as exc:
            raise SECRequestError(f"Invalid filing date format: {value}") from exc

    def _parse_optional_date(self, value: str | None) -> date | None:
        if not value:
            return None

        return self._parse_date(value)


class SECProvider(EdgarProvider):
    pass