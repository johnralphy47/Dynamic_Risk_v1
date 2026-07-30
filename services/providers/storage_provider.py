import json
import os
from abc import abstractmethod
from pathlib import Path

from models.exceptions import DocumentStorageError
from services.providers.base_provider import BaseProvider


class StorageProvider(BaseProvider):
    @abstractmethod
    def save(self, path: str, content: str) -> int:
        raise NotImplementedError

    @abstractmethod
    def save_json(self, path: str, data: dict) -> None:
        raise NotImplementedError

    @abstractmethod
    def exists(self, path: str) -> bool:
        raise NotImplementedError

    @abstractmethod
    def resolve(self, path: str) -> str:
        raise NotImplementedError

    def fetch(self, *args, **kwargs):
        raise NotImplementedError


class LocalStorageProvider(StorageProvider):
    def __init__(self, base_path: str):
        self.base_path = Path(base_path)

    def save(self, path: str, content: str) -> int:
        full_path = self.base_path / path
        try:
            full_path.parent.mkdir(parents=True, exist_ok=True)
            full_path.write_text(content, encoding="utf-8")
            return full_path.stat().st_size
        except OSError as exc:
            raise DocumentStorageError(f"Failed to write file {full_path}: {exc}") from exc

    def save_json(self, path: str, data: dict) -> None:
        full_path = self.base_path / path
        try:
            full_path.parent.mkdir(parents=True, exist_ok=True)
            full_path.write_text(json.dumps(data, indent=2, default=str), encoding="utf-8")
        except OSError as exc:
            raise DocumentStorageError(f"Failed to write JSON {full_path}: {exc}") from exc

    def exists(self, path: str) -> bool:
        return (self.base_path / path).exists()

    def resolve(self, path: str) -> str:
        return str(self.base_path / path)
