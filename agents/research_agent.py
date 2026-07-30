import logging
import os

from state import DynamicRiskState
from config import AppConfig
from services.research_analysis_service import ResearchAnalysisService
from services.llm_service import LLMService

logger = logging.getLogger(__name__)


def _build_llm_service(config: AppConfig) -> LLMService:
    from services.providers.gemini_provider import GeminiProvider
    return LLMService(provider=GeminiProvider(config), config=config)


def research_agent(state: DynamicRiskState) -> DynamicRiskState:
    documents = state.get("documents", [])
    raw_data = state.get("raw_data", {})
    company = raw_data.get("company")

    if not documents or not company:
        return {"research_result": {"findings": [], "error": "No documents or company available"}}

    ticker = company.ticker.upper()
    config = AppConfig()

    try:
        llm_service = _build_llm_service(config)
        service = ResearchAnalysisService(llm_service=llm_service, config=config)
        findings = service.analyze(documents, ticker)

        return {
            "research_result": {
                "ticker": ticker,
                "findings_count": len(findings),
                "findings": [
                    {
                        "query": f.query,
                        "summary": f.summary,
                        "key_points": f.key_points,
                        "confidence": f.confidence.score,
                        "confidence_label": f.confidence.label,
                        "citations_count": len(f.citations),
                    }
                    for f in findings
                ],
            }
        }

    except Exception as exc:
        logger.error("research_agent failed for ticker=%s: %s", ticker, exc)
        return {"research_result": {"findings": [], "error": str(exc)}}
