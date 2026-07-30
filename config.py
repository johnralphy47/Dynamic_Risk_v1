import os
from dataclasses import dataclass

@dataclass(frozen=True)
class AppConfig:
    app_name: str = os.getenv("APP_NAME", "dynamic-risk")
    env: str = os.getenv("ENV", "dev")
    http_timeout_seconds: float = float(os.getenv("HTTP_TIMEOUT_SECONDS", "30"))
    http_retries: int = int(os.getenv("HTTP_RETRIES", "3"))
    user_agent: str = os.getenv("USER_AGENT", "DynamicRisk/1.0")
    sec_base_url: str = os.getenv("SEC_BASE_URL", "https://data.sec.gov")
    storage_base_path: str = os.getenv("STORAGE_BASE_PATH", "data/filings")
    embedding_model: str = os.getenv("EMBEDDING_MODEL", "all-MiniLM-L6-v2")
    chunk_size: int = int(os.getenv("CHUNK_SIZE", "800"))
    chunk_overlap: int = int(os.getenv("CHUNK_OVERLAP", "100"))
    top_k_results: int = int(os.getenv("TOP_K_RESULTS", "5"))
    gemini_api_key: str = os.getenv("GEMINI_API_KEY", "")
    gemini_model: str = os.getenv("GEMINI_MODEL", "gemini-2.0-flash")
    llm_temperature: float = float(os.getenv("LLM_TEMPERATURE", "0.2"))
    llm_max_tokens: int = int(os.getenv("LLM_MAX_TOKENS", "4096"))
    llm_retries: int = int(os.getenv("LLM_RETRIES", "3"))
    llm_timeout_seconds: float = float(os.getenv("LLM_TIMEOUT_SECONDS", "60"))