from dataclasses import dataclass, field
from typing import List, Optional
from models.document import DocumentType


@dataclass(frozen=True)
class ChunkMetadata:
    ticker: str
    cik: str
    accession_number: str
    document_type: DocumentType
    section: str
    chunk_index: int
    total_chunks: int


@dataclass
class DocumentChunk:
    chunk_id: str
    text: str
    metadata: ChunkMetadata
    embedding: Optional[List[float]] = field(default=None)
