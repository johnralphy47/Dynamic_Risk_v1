from dataclasses import dataclass, field
from typing import List
from models.citation import Citation
from models.confidence_score import ConfidenceScore


@dataclass(frozen=True)
class ResearchFinding:
    ticker: str
    query: str
    summary: str
    key_points: List[str]
    citations: List[Citation]
    confidence: ConfidenceScore
    raw_llm_response: str

    @property
    def is_high_confidence(self) -> bool:
        return self.confidence.label == "HIGH"
