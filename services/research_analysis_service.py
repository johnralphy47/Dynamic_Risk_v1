import logging
from typing import List

from config import AppConfig
from models.citation import Citation
from models.confidence_score import ConfidenceScore
from models.document import Document
from models.exceptions import LLMResponseParseError
from models.research_finding import ResearchFinding
from models.research_context import ResearchContext
from services.llm_service import LLMService
from services.rag_service import RAGService
from utils.prompt_loader import load_prompt

logger = logging.getLogger(__name__)

_QUERY_PROMPT_MAP = {
    "revenue growth and financial performance": "research/financial_analysis.md",
    "risk factors and material risks":          "research/extract_risks.md",
    "debt obligations and liquidity":           "research/financial_analysis.md",
    "management discussion and analysis":       "research/summarize.md",
    "legal proceedings and contingencies":      "research/summarize.md",
}

_QUERIES = list(_QUERY_PROMPT_MAP.keys())


class ResearchAnalysisService:

    def __init__(
        self,
        llm_service: LLMService,
        rag_service: RAGService | None = None,
        config: AppConfig | None = None,
    ):
        self.config = config or AppConfig()
        self._llm = llm_service
        self._rag = rag_service or RAGService(config=self.config)
        self._system_prompt = load_prompt("research/system.md")

    def analyze(self, documents: List[Document], ticker: str) -> List[ResearchFinding]:
        self._rag.index(documents)
        findings: List[ResearchFinding] = []

        for query in _QUERIES:
            context = self._rag.query(query, ticker)
            if not context.chunks:
                logger.warning("No chunks retrieved for query=%r ticker=%s", query, ticker)
                continue
            finding = self._analyze_context(context)
            if finding:
                findings.append(finding)

        return findings

    def _analyze_context(self, context: ResearchContext) -> ResearchFinding | None:
        prompt_file = _QUERY_PROMPT_MAP.get(context.query, "research/summarize.md")
        prompt = load_prompt(
            prompt_file,
            ticker=context.ticker,
            query=context.query,
            context=context.combined_text[:6000],
        )

        try:
            response = self._llm.complete_json_response(
                prompt=prompt,
                system_prompt=self._system_prompt,
            )
        except LLMResponseParseError as exc:
            logger.error("LLM parse error for query=%r: %s", context.query, exc)
            return None

        return self._build_finding(context, response.parsed, response.content)

    def _build_finding(
        self,
        context: ResearchContext,
        data: dict,
        raw_llm_response: str,
    ) -> ResearchFinding:
        key_points = data.get("key_points", [])
        if not isinstance(key_points, list):
            key_points = []

        raw_citations = data.get("citations", [])
        if not isinstance(raw_citations, list):
            raw_citations = []

        citations = [
            self._build_citation(context, c)
            for c in raw_citations
            if isinstance(c, dict)
        ]

        raw_confidence = data.get("confidence", {})
        try:
            confidence = ConfidenceScore(
                score=float(raw_confidence.get("score", 0.5)),
                rationale=raw_confidence.get("rationale", ""),
            )
        except (ValueError, TypeError):
            confidence = ConfidenceScore(score=0.5, rationale="Could not parse confidence.")

        return ResearchFinding(
            ticker=context.ticker,
            query=context.query,
            summary=data.get("summary", "") if isinstance(data.get("summary", ""), str) else "",
            key_points=[point for point in key_points if isinstance(point, str)],
            citations=citations,
            confidence=confidence,
            raw_llm_response=raw_llm_response,
        )

    def _build_citation(self, context: ResearchContext, raw: dict) -> Citation:
        requested_accession = raw.get("accession_number", "")
        requested_section = raw.get("section", "")
        chunk = next(
            (
                candidate for candidate in context.chunks
                if candidate.metadata.accession_number == requested_accession
                and candidate.metadata.section == requested_section
            ),
            None,
        )
        if chunk is None:
            chunk = next(
                (candidate for candidate in context.chunks if candidate.metadata.section == requested_section),
                context.chunks[0],
            )

        requested_excerpt = raw.get("excerpt", "")
        excerpt = (
            requested_excerpt[:150]
            if isinstance(requested_excerpt, str) and requested_excerpt in chunk.text
            else chunk.text[:150]
        )

        return Citation(
            accession_number=chunk.metadata.accession_number,
            document_type=chunk.metadata.document_type,
            section=chunk.metadata.section,
            chunk_index=chunk.metadata.chunk_index,
            excerpt=excerpt,
        )
