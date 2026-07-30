from dataclasses import dataclass, field
from typing import List
from models.document_chunk import DocumentChunk


@dataclass(frozen=True)
class ResearchContext:
    query: str
    ticker: str
    chunks: List[DocumentChunk] = field(default_factory=list)

    @property
    def combined_text(self) -> str:
        return "\n\n".join(chunk.text for chunk in self.chunks)
