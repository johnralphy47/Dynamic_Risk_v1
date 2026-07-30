from dataclasses import dataclass, field
from datetime import date
from typing import Optional, List


@dataclass(frozen=True)
class SECFiling:
    accession_number: str
    filing_type: str
    filing_date: date

    primary_document: str
    filing_url: str

    description: Optional[str] = None
    report_date: Optional[date] = None
    is_inline_xbrl: bool = False

@dataclass(frozen=True)
class SECFilings:
    company_name: str
    cik: str
    filings: List[SECFiling] = field(default_factory=list)

    @property
    def latest_10k(self):
        return next(
            (f for f in self.filings if f.filing_type == "10-K"),
            None,
        )

    @property
    def latest_10q(self):
        return next(
            (f for f in self.filings if f.filing_type == "10-Q"),
            None,
        )

    @property
    def latest_8k(self):
        return next(
            (f for f in self.filings if f.filing_type == "8-K"),
            None,
        )