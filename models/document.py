from dataclasses import dataclass
from datetime import datetime
from enum import Enum
from typing import Optional


class DocumentType(str, Enum):
    FILING_10K = "10-K"
    FILING_10Q = "10-Q"
    FILING_8K = "8-K"
    OTHER = "OTHER"


@dataclass(frozen=True)
class DocumentMetadata:
    ticker: str
    cik: str
    accession_number: str
    document_type: DocumentType
    source_url: str
    downloaded_at: datetime
    file_path: str
    file_size_bytes: int


@dataclass(frozen=True)
class Document:
    metadata: DocumentMetadata
    content: Optional[str] = None
