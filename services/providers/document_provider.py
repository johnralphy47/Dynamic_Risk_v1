import httpx

from config import AppConfig
from models.exceptions import DocumentDownloadError
from services.http_client import HttpClient
from services.providers.base_provider import BaseProvider


class DocumentProvider(BaseProvider):
    def __init__(self, config: AppConfig | None = None, http_client: HttpClient | None = None):
        self.config = config or AppConfig()
        self._http = http_client or HttpClient(self.config)

    def fetch(self, url: str) -> str:
        for attempt in range(1, self.config.http_retries + 1):
            try:
                response = self._http.client.get(
                    url,
                    headers={"Accept": "text/html,application/xhtml+xml,*/*"},
                )
                response.raise_for_status()
                return response.text
            except httpx.HTTPStatusError as exc:
                if attempt == self.config.http_retries:
                    raise DocumentDownloadError(
                        f"HTTP {exc.response.status_code} downloading {url}"
                    ) from exc
            except httpx.RequestError as exc:
                if attempt == self.config.http_retries:
                    raise DocumentDownloadError(
                        f"Request error downloading {url}: {exc}"
                    ) from exc
