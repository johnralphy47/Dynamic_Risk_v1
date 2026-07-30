from config import AppConfig
from services.http_client import HttpClient

class BaseService:
    def __init__(self, config: AppConfig | None = None, http_client: HttpClient | None = None):
        self.config = config or AppConfig()
        self.http_client = http_client or HttpClient(self.config)