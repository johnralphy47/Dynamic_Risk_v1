from typing import Any

from services.providers.sec_provider import EdgarProvider

class SECService:
    @staticmethod
    def get_filings(company: Any) -> Any:
        provider = EdgarProvider()
        return provider.fetch(company)
