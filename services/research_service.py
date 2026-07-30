from typing import List

from config import AppConfig
from models.document import Document
from models.research_context import ResearchContext
from services.providers.embedding_provider import EmbeddingProvider
from services.providers.vector_store_provider import VectorStoreProvider
from services.rag_service import RAGService


class ResearchService:
    """
    Facade over RAGService.
    Preserves the original interface while delegating all work
    to the correctly layered Phase 6B retrieval stack.
    """

    def __init__(
        self,
        config: AppConfig | None = None,
        embedding_provider: EmbeddingProvider | None = None,
        vector_store: VectorStoreProvider | None = None,
    ):
        self._rag = RAGService(
            config=config,
            embedding_provider=embedding_provider,
            vector_store=vector_store,
        )

    def index_documents(self, documents: List[Document]) -> int:
        return self._rag.index(documents)

    def search(self, query: str, ticker: str) -> ResearchContext:
        return self._rag.query(query, ticker)
