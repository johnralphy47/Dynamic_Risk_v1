from dataclasses import dataclass

@dataclass(frozen=True)
class Company:
    company_name: str
    ticker: str
    cik: str
    exchange: str
    sector: str
    industry: str
    country: str