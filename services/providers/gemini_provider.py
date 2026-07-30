import time
import json
from typing import Any

try:
    from google import genai
    from google.genai import types
except ImportError:  # Keep non-Gemini paths and mocked tests usable without the optional SDK.
    genai = None
    types = None

from config import AppConfig
from models.exceptions import (
    LLMAuthenticationError,
    LLMProviderError,
    LLMRateLimitError,
    LLMResponseParseError,
    LLMTimeoutError,
)
from models.llm_request import LLMRequest
from models.llm_response import LLMResponse, TokenUsage
from services.providers.llm_provider import BaseLLMProvider


class GeminiProvider(BaseLLMProvider):

    def __init__(self, config: AppConfig | None = None):
        self.config = config or AppConfig()
        if not self.config.gemini_api_key:
            raise LLMAuthenticationError("GEMINI_API_KEY is not set.")
        if genai is None:
            raise LLMProviderError(
                "Gemini support requires the 'google-genai' package. "
                "Install the project requirements before using GeminiProvider."
            )
        self._client = genai.Client(
            api_key=self.config.gemini_api_key,
            http_options=types.HttpOptions(
                timeout=int(self.config.llm_timeout_seconds * 1000),
            ),
        )

    def generate(self, request: LLMRequest) -> LLMResponse:
        model_name = request.model or self.config.gemini_model
        last_exc: Exception = RuntimeError("No attempts made")

        for attempt in range(1, self.config.llm_retries + 1):
            try:
                return self._call(request, model_name)
            except LLMRateLimitError as exc:
                last_exc = exc
                if attempt < self.config.llm_retries:
                    time.sleep(2 ** attempt)
            except (LLMAuthenticationError, LLMResponseParseError):
                raise
            except LLMTimeoutError as exc:
                last_exc = exc
                if attempt < self.config.llm_retries:
                    time.sleep(1)
            except LLMProviderError as exc:
                last_exc = exc
                if attempt < self.config.llm_retries:
                    time.sleep(1)

        raise last_exc

    def _call(self, request: LLMRequest, model_name: str) -> LLMResponse:
        try:
            generation_options: dict[str, Any] = {
                "system_instruction": request.system_prompt or None,
                "temperature": request.temperature,
                "max_output_tokens": request.max_tokens,
            }
            if request.response_format == "json":
                generation_options["response_mime_type"] = "application/json"
            generation_config = types.GenerateContentConfig(**generation_options)

            t0 = time.monotonic()
            response = self._client.models.generate_content(
                model=model_name,
                contents=request.prompt,
                config=generation_config,
            )
            latency_ms = (time.monotonic() - t0) * 1000

            content = response.text.strip()
            usage = self._extract_usage(response)
            parsed = self._try_parse_json(content)

            return LLMResponse(
                content=content,
                model=model_name,
                usage=usage,
                latency_ms=latency_ms,
                parsed=parsed,
                request_id=request.request_id,
            )

        except Exception as exc:
            self._raise_domain_exception(exc)

    def _extract_usage(self, response) -> TokenUsage:
        try:
            meta = response.usage_metadata
            return TokenUsage(
                prompt_tokens=meta.prompt_token_count or 0,
                completion_tokens=meta.candidates_token_count or 0,
                total_tokens=meta.total_token_count or 0,
            )
        except Exception:
            return TokenUsage()

    def _try_parse_json(self, content: str):
        try:
            cleaned = content.strip()
            if cleaned.startswith("```"):
                lines = cleaned.splitlines()
                cleaned = "\n".join(
                    l for l in lines
                    if not l.strip().startswith("```")
                )
            return json.loads(cleaned)
        except (json.JSONDecodeError, ValueError):
            return None

    def _raise_domain_exception(self, exc: Exception):
        msg = str(exc).lower()
        if "api_key" in msg or "authentication" in msg or "permission" in msg or "403" in msg:
            raise LLMAuthenticationError(f"Gemini authentication failed: {exc}") from exc
        if "quota" in msg or "rate" in msg or "429" in msg:
            raise LLMRateLimitError(f"Gemini rate limit exceeded: {exc}") from exc
        if "timeout" in msg or "deadline" in msg:
            raise LLMTimeoutError(f"Gemini request timed out: {exc}") from exc
        raise LLMProviderError(f"Gemini provider error: {exc}") from exc
