from typing import List

from config import AppConfig
from models.document import Document
from models.research_context import ResearchContext
from services.providers.embedding_provider import (
    EmbeddingProvider,
    SentenceTransformerEmbeddingProvider,
)
from services.providers.vector_store_provider import (
    InMemoryVectorStoreProvider,
    VectorStoreProvider,
)
from services.retrieval_service import RetrievalService
from services.vector_store_service import VectorStoreService


class RAGService:
    def __init__(
        self,
        config: AppConfig | None = None,
        embedding_provider: EmbeddingProvider | None = None,
        vector_store: VectorStoreProvider | None = None,
    ):
        self.config = config or AppConfig()
        self._embedding_provider = embedding_provider or SentenceTransformerEmbeddingProvider(self.config)
        self._vector_store = vector_store or InMemoryVectorStoreProvider()

        self._ingestion = VectorStoreService(
            config=self.config,
            embedding_provider=self._embedding_provider,
            vector_store=self._vector_store,
        )
        self._retrieval = RetrievalService(
            vector_store=self._vector_store,
            config=self.config,
            embedding_provider=self._embedding_provider,
        )

    def index(self, documents: List[Document]) -> int:
        """Ingest documents into the vector store. Returns total chunks indexed."""
        return self._ingestion.index(documents)

    def query(self, query: str, ticker: str) -> ResearchContext:
        """Retrieve relevant chunks for a query and return a typed ResearchContext."""
        chunks = self._retrieval.retrieve(query, ticker)
        return ResearchContext(query=query, ticker=ticker.upper(), chunks=chunks)
