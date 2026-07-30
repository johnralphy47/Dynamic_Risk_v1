from state import DynamicRiskState

from services.company_service import CompanyService
from services.sec_service import SECService
from services.document_service import DocumentService
from services.market_service import MarketService
from services.news_service import NewsService
from services.internal_data_service import InternalDataService


def data_agent(state: DynamicRiskState) -> DynamicRiskState:
    company = CompanyService.resolve(state["company_name"])
    filings = SECService.get_filings(company)
    documents = DocumentService().download_filings(company, filings)
    market = MarketService.get_market_data(company)
    news = NewsService.get_news(company)
    internal = InternalDataService.get_counterparty_data(company)

    return {
        "raw_data": {
            "company": company,
            "filings": filings,
            "market_data": market,
            "news": news,
            "internal_data": internal,
        },
        "documents": documents,
    }