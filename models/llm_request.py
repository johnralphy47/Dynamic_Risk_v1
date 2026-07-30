from dataclasses import dataclass, field
from typing import Optional


@dataclass(frozen=True)
class LLMRequest:
    prompt: str
    system_prompt: str = ""
    model: str = ""
    temperature: float = 0.2
    max_tokens: int = 4096
    response_format: str = "json"
    request_id: Optional[str] = None
