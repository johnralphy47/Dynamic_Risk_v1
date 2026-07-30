import json
import os
from datetime import datetime, timezone
from pathlib import Path
from typing import List

from config import AppConfig
from models.company import Company
from models.document import Document, DocumentMetadata, DocumentType
from models.filing import SECFiling, SECFilings
from services.providers.document_provider import DocumentProvider
from services.providers.storage_provider import LocalStorageProvider, StorageProvider


def _resolve_document_type(filing_type: str) -> DocumentType:
    try:
        return DocumentType(filing_type)
    except ValueError:
        return DocumentType.OTHER


class DocumentService:
    def __init__(
        self,
        config: AppConfig | None = None,
        storage: StorageProvider | None = None,
        provider: DocumentProvider | None = None,
    ):
        self.config = config or AppConfig()
        self.storage = storage or LocalStorageProvider(self.config.storage_base_path)
        self.provider = provider or DocumentProvider(self.config)

    def download_filings(self, company: Company, filings: SECFilings) -> List[Document]:
        documents: List[Document] = []
        for filing in filings.filings:
            doc = self._download_one(company, filing)
            if doc:
                documents.append(doc)
        return documents

    def _download_one(self, company: Company, filing: SECFiling) -> Document | None:
        ticker = company.ticker.upper()
        accession_clean = filing.accession_number.replace("-", "")
        relative_html = f"{ticker}/{accession_clean}/{filing.primary_document}"
        relative_meta = f"{ticker}/{accession_clean}/metadata.json"
        cik_raw = filing.accession_number.split("-")[0].lstrip("0") or company.cik

        if self.storage.exists(relative_html):
            file_path = self.storage.resolve(relative_html)
            file_size = os.path.getsize(file_path) if os.path.exists(file_path) else 0
            metadata = self._load_existing_metadata(relative_meta)
            if metadata is None:
                metadata = DocumentMetadata(
                    ticker=ticker,
                    cik=cik_raw,
                    accession_number=filing.accession_number,
                    document_type=_resolve_document_type(filing.filing_type),
                    source_url=filing.filing_url,
                    downloaded_at=datetime.now(timezone.utc),
                    file_path=file_path,
                    file_size_bytes=file_size,
                )
            else:
                metadata = DocumentMetadata(
                    ticker=metadata.ticker,
                    cik=metadata.cik,
                    accession_number=metadata.accession_number,
                    document_type=metadata.document_type,
                    source_url=metadata.source_url,
                    downloaded_at=metadata.downloaded_at,
                    file_path=file_path,
                    file_size_bytes=file_size,
                )
            return Document(metadata=metadata)

        html = self.provider.fetch(filing.filing_url)
        downloaded_at = datetime.now(timezone.utc)
        file_size = self.storage.save(relative_html, html)
        file_path = self.storage.resolve(relative_html)

        metadata = DocumentMetadata(
            ticker=ticker,
            cik=cik_raw,
            accession_number=filing.accession_number,
            document_type=_resolve_document_type(filing.filing_type),
            source_url=filing.filing_url,
            downloaded_at=downloaded_at,
            file_path=file_path,
            file_size_bytes=file_size,
        )

        self.storage.save_json(relative_meta, {
            "ticker": metadata.ticker,
            "cik": metadata.cik,
            "accession_number": metadata.accession_number,
            "document_type": metadata.document_type.value,
            "source_url": metadata.source_url,
            "downloaded_at": metadata.downloaded_at.isoformat(),
            "file_path": metadata.file_path,
            "file_size_bytes": metadata.file_size_bytes,
        })

        return Document(metadata=metadata)

    def _load_existing_metadata(self, relative_meta: str) -> DocumentMetadata | None:
        if not self.storage.exists(relative_meta):
            return None

        try:
            meta_path = Path(self.storage.resolve(relative_meta))
            raw = meta_path.read_text(encoding="utf-8")
            data = json.loads(raw)
            return DocumentMetadata(
                ticker=data["ticker"],
                cik=data["cik"],
                accession_number=data["accession_number"],
                document_type=_resolve_document_type(data["document_type"]),
                source_url=data["source_url"],
                downloaded_at=datetime.fromisoformat(data["downloaded_at"]),
                file_path=data.get("file_path", ""),
                file_size_bytes=int(data.get("file_size_bytes", 0)),
            )
        except Exception:
            return None
