import json
import logging
import uuid
from typing import Any, Optional

from config import AppConfig
from models.exceptions import LLMResponseParseError
from models.llm_request import LLMRequest
from models.llm_response import LLMResponse
from services.providers.llm_provider import BaseLLMProvider

logger = logging.getLogger(__name__)


class LLMService:

    def __init__(
        self,
        provider: BaseLLMProvider,
        config: AppConfig | None = None,
    ):
        self._provider = provider
        self.config = config or AppConfig()

    def complete(
        self,
        prompt: str,
        system_prompt: str = "",
        temperature: Optional[float] = None,
        max_tokens: Optional[int] = None,
        request_id: Optional[str] = None,
    ) -> LLMResponse:
        request = LLMRequest(
            prompt=self._validate_prompt(prompt),
            system_prompt=system_prompt,
            model=self.config.gemini_model,
            temperature=temperature if temperature is not None else self.config.llm_temperature,
            max_tokens=max_tokens if max_tokens is not None else self.config.llm_max_tokens,
            request_id=request_id or str(uuid.uuid4()),
        )

        response = self._provider.generate(request)

        logger.info(
            "LLM call completed | model=%s | tokens=%d | latency=%.0fms | request_id=%s",
            response.model,
            response.usage.total_tokens,
            response.latency_ms,
            response.request_id,
        )

        return response

    def complete_json(
        self,
        prompt: str,
        system_prompt: str = "",
        temperature: Optional[float] = None,
        request_id: Optional[str] = None,
    ) -> Any:
        return self.complete_json_response(
            prompt=prompt,
            system_prompt=system_prompt,
            temperature=temperature,
            request_id=request_id,
        ).parsed

    def complete_json_response(
        self,
        prompt: str,
        system_prompt: str = "",
        temperature: Optional[float] = None,
        request_id: Optional[str] = None,
    ) -> LLMResponse:
        """Return a response whose parsed payload is a JSON object.

        Keeping parsing validation here lets analysis services retain the raw
        response for auditability without coupling to a provider implementation.
        """
        response = self.complete(
            prompt=prompt,
            system_prompt=system_prompt,
            temperature=temperature,
            request_id=request_id,
        )

        if isinstance(response.parsed, dict):
            return response

        raise LLMResponseParseError(
            f"LLM response was not a valid JSON object. "
            f"request_id={response.request_id} | "
            f"content_preview={response.content[:200]}"
        )

    @staticmethod
    def _validate_prompt(prompt: str) -> str:
        if not prompt or not prompt.strip():
            raise ValueError("Prompt must not be empty.")
        return prompt.strip()
