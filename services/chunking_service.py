import re
import uuid
from typing import List

from config import AppConfig
from models.document import Document
from models.document_chunk import ChunkMetadata, DocumentChunk

_SECTION_PATTERNS = [
    (re.compile(r"item\s+1a[^a-z]", re.I), "Risk Factors"),
    (re.compile(r"item\s+1b[^a-z]", re.I), "Unresolved Staff Comments"),
    (re.compile(r"item\s+1[^a-z]",  re.I), "Business"),
    (re.compile(r"item\s+2[^a-z]",  re.I), "Properties"),
    (re.compile(r"item\s+3[^a-z]",  re.I), "Legal Proceedings"),
    (re.compile(r"item\s+7a[^a-z]", re.I), "Market Risk"),
    (re.compile(r"item\s+7[^a-z]",  re.I), "MD&A"),
    (re.compile(r"item\s+8[^a-z]",  re.I), "Financial Statements"),
    (re.compile(r"item\s+9[^a-z]",  re.I), "Controls and Procedures"),
]


def detect_section(text: str) -> str:
    for pattern, label in _SECTION_PATTERNS:
        if pattern.search(text[:120]):
            return label
    return "General"


def chunk_text(text: str, chunk_size: int, overlap: int) -> List[str]:
    paragraphs = [p.strip() for p in re.split(r"\n{2,}", text) if p.strip()]
    chunks: List[str] = []
    buffer = ""

    for para in paragraphs:
        candidate = (buffer + "\n\n" + para).strip() if buffer else para
        if len(candidate) <= chunk_size:
            buffer = candidate
        else:
            if buffer:
                chunks.append(buffer)
            if len(para) > chunk_size:
                sentences = re.split(r"(?<=[.!?])\s+", para)
                sub = ""
                for sent in sentences:
                    trial = (sub + " " + sent).strip() if sub else sent
                    if len(trial) <= chunk_size:
                        sub = trial
                    else:
                        if sub:
                            chunks.append(sub)
                        words = sent.split()
                        sub = ""
                        for word in words:
                            trial = (sub + " " + word).strip() if sub else word
                            if len(trial) <= chunk_size:
                                sub = trial
                            else:
                                if sub:
                                    chunks.append(sub)
                                sub = word
                if sub:
                    chunks.append(sub)
                buffer = ""
            else:
                buffer = para

    if buffer:
        chunks.append(buffer)

    if overlap > 0 and len(chunks) > 1:
        overlapped = [chunks[0]]
        for i in range(1, len(chunks)):
            tail = chunks[i - 1][-overlap:]
            overlapped.append((tail + " " + chunks[i]).strip())
        return overlapped

    return chunks


class ChunkingService:
    def __init__(self, config: AppConfig | None = None):
        self.config = config or AppConfig()

    def chunk(self, document: Document, clean_text: str) -> List[DocumentChunk]:
        if not clean_text:
            return []

        raw_chunks = chunk_text(clean_text, self.config.chunk_size, self.config.chunk_overlap)
        total = len(raw_chunks)

        return [
            DocumentChunk(
                chunk_id=str(uuid.uuid4()),
                text=text,
                metadata=ChunkMetadata(
                    ticker=document.metadata.ticker,
                    cik=document.metadata.cik,
                    accession_number=document.metadata.accession_number,
                    document_type=document.metadata.document_type,
                    section=detect_section(text),
                    chunk_index=i,
                    total_chunks=total,
                ),
            )
            for i, text in enumerate(raw_chunks)
        ]
