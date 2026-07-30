from abc import abstractmethod
from typing import List

from config import AppConfig
from models.exceptions import EmbeddingError
from services.providers.base_provider import BaseProvider


class EmbeddingProvider(BaseProvider):
    @abstractmethod
    def embed(self, texts: List[str]) -> List[List[float]]:
        raise NotImplementedError

    def fetch(self, *args, **kwargs):
        raise NotImplementedError


class SentenceTransformerEmbeddingProvider(EmbeddingProvider):
    def __init__(self, config: AppConfig | None = None):
        self.config = config or AppConfig()
        self._model = None

    def _load(self):
        if self._model is None:
            try:
                from sentence_transformers import SentenceTransformer
                self._model = SentenceTransformer(self.config.embedding_model)
            except Exception as exc:
                raise EmbeddingError(f"Failed to load embedding model '{self.config.embedding_model}': {exc}") from exc

    def embed(self, texts: List[str]) -> List[List[float]]:
        if not texts:
            return []
        self._load()
        try:
            vectors = self._model.encode(texts, show_progress_bar=False, convert_to_numpy=True)
            return [v.tolist() for v in vectors]
        except Exception as exc:
            raise EmbeddingError(f"Embedding generation failed: {exc}") from exc
