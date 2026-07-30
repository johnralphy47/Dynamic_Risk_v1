from pathlib import Path
from typing import List

from config import AppConfig
from models.document import Document
from models.document_chunk import DocumentChunk
from services.chunking_service import ChunkingService
from services.document_parser import clean_text, parse_html
from services.embedding_service import EmbeddingService
from services.providers.embedding_provider import (
    EmbeddingProvider,
    SentenceTransformerEmbeddingProvider,
)
from services.providers.vector_store_provider import (
    InMemoryVectorStoreProvider,
    VectorStoreProvider,
)


class VectorStoreService:
    def __init__(
        self,
        config: AppConfig | None = None,
        embedding_provider: EmbeddingProvider | None = None,
        vector_store: VectorStoreProvider | None = None,
    ):
        self.config = config or AppConfig()
        self._embedding_provider = embedding_provider or SentenceTransformerEmbeddingProvider(self.config)
        self._store = vector_store or InMemoryVectorStoreProvider()
        self._chunker = ChunkingService(self.config)
        self._embedder = EmbeddingService(self.config, self._embedding_provider)

    def index(self, documents: List[Document]) -> int:
        """
        Full ingestion pipeline for a list of Documents.
        Reads HTML from disk → parses → cleans → chunks → embeds → indexes.
        Returns total number of chunks indexed.
        """
        total = 0
        for doc in documents:
            html = self._read(doc)
            if not html:
                continue
            raw_text = parse_html(html)
            cleaned = clean_text(raw_text)
            chunks = self._chunker.chunk(doc, cleaned)
            if not chunks:
                continue
            self._embedder.embed_chunks(chunks)
            self._store.index(chunks)
            total += len(chunks)
        return total

    def search(self, query_embedding: List[float], top_k: int) -> List[DocumentChunk]:
        return self._store.search(query_embedding, top_k)

    @property
    def store(self) -> VectorStoreProvider:
        return self._store

    def _read(self, doc: Document) -> str:
        path = Path(doc.metadata.file_path)
        if not path.exists():
            return ""
        return path.read_text(encoding="utf-8", errors="replace")
