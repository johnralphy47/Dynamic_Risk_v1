from typing import List

from config import AppConfig
from models.document_chunk import DocumentChunk
from services.providers.embedding_provider import (
    EmbeddingProvider,
    SentenceTransformerEmbeddingProvider,
)
from services.providers.vector_store_provider import VectorStoreProvider


class RetrievalService:
    def __init__(
        self,
        vector_store: VectorStoreProvider,
        config: AppConfig | None = None,
        embedding_provider: EmbeddingProvider | None = None,
    ):
        self.config = config or AppConfig()
        self._store = vector_store
        self._embedding_provider = embedding_provider or SentenceTransformerEmbeddingProvider(self.config)

    def retrieve(self, query: str, ticker: str) -> List[DocumentChunk]:
        """Embed query, search vector store, return top-k chunks filtered to ticker."""
        vectors = self._embedding_provider.embed([query])
        results = self._store.search(vectors[0], top_k=self.config.top_k_results)
        return [c for c in results if c.metadata.ticker == ticker.upper()]
