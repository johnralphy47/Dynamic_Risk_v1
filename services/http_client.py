import httpx
from config import AppConfig


class HttpClient:
    def __init__(self, config: AppConfig | None = None):
        self.config = config or AppConfig()
        self.client = httpx.Client(
            timeout=self.config.http_timeout_seconds,
            headers={"User-Agent": self.config.user_agent, "Accept": "application/json"},
        )

    def get_json(self, url: str, params: dict | None = None) -> dict:
        response = self.client.get(url, params=params)
        response.raise_for_status()
        return response.json()