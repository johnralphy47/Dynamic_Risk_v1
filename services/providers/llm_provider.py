from abc import abstractmethod

from models.llm_request import LLMRequest
from models.llm_response import LLMResponse
from services.providers.base_provider import BaseProvider


class BaseLLMProvider(BaseProvider):

    @abstractmethod
    def generate(self, request: LLMRequest) -> LLMResponse:
        raise NotImplementedError

    def fetch(self, *args, **kwargs):
        raise NotImplementedError
