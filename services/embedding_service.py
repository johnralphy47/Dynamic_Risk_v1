from typing import List

from config import AppConfig
from models.document_chunk import DocumentChunk
from services.providers.embedding_provider import (
    EmbeddingProvider,
    SentenceTransformerEmbeddingProvider,
)


class EmbeddingService:
    def __init__(
        self,
        config: AppConfig | None = None,
        provider: EmbeddingProvider | None = None,
    ):
        self.config = config or AppConfig()
        self._provider = provider or SentenceTransformerEmbeddingProvider(self.config)

    def embed_chunks(self, chunks: List[DocumentChunk]) -> List[DocumentChunk]:
        """Attach embeddings to each chunk in-place. Returns the same list."""
        if not chunks:
            return chunks
        vectors = self._provider.embed([c.text for c in chunks])
        for chunk, vector in zip(chunks, vectors):
            chunk.embedding = vector
        return chunks
