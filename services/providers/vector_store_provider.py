from abc import abstractmethod
from typing import List

from models.document_chunk import DocumentChunk
from models.exceptions import VectorStoreError
from services.providers.base_provider import BaseProvider


class VectorStoreProvider(BaseProvider):
    @abstractmethod
    def index(self, chunks: List[DocumentChunk]) -> None:
        raise NotImplementedError

    @abstractmethod
    def search(self, query_embedding: List[float], top_k: int) -> List[DocumentChunk]:
        raise NotImplementedError

    def fetch(self, *args, **kwargs):
        raise NotImplementedError


class InMemoryVectorStoreProvider(VectorStoreProvider):
    def __init__(self):
        self._chunks: List[DocumentChunk] = []

    def index(self, chunks: List[DocumentChunk]) -> None:
        for chunk in chunks:
            if chunk.embedding is None:
                raise VectorStoreError(f"Chunk '{chunk.chunk_id}' has no embedding — embed before indexing.")
        self._chunks.extend(chunks)

    def search(self, query_embedding: List[float], top_k: int) -> List[DocumentChunk]:
        if not self._chunks:
            return []
        try:
            import numpy as np
            q = np.array(query_embedding, dtype=np.float32)
            q_norm = q / (np.linalg.norm(q) + 1e-10)

            scores = []
            for chunk in self._chunks:
                v = np.array(chunk.embedding, dtype=np.float32)
                v_norm = v / (np.linalg.norm(v) + 1e-10)
                scores.append(float(np.dot(q_norm, v_norm)))

            top_indices = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)[:top_k]
            return [self._chunks[i] for i in top_indices]
        except Exception as exc:
            raise VectorStoreError(f"Vector search failed: {exc}") from exc

    def clear(self) -> None:
        self._chunks = []

    @property
    def count(self) -> int:
        return len(self._chunks)
