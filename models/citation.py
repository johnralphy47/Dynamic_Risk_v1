from dataclasses import dataclass
from models.document import DocumentType


@dataclass(frozen=True)
class Citation:
    accession_number: str
    document_type: DocumentType
    section: str
    chunk_index: int
    excerpt: str
