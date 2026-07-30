class CompanyNotFoundError(Exception):
    """Raised when the company cannot be resolved."""

class AmbiguousCompanyError(Exception):
    """Raised when multiple companies match the input."""

class DynamicRiskError(Exception):
    """Base exception for the application."""


class CompanyError(DynamicRiskError):
    """Base company exception."""


class SECError(DynamicRiskError):
    """Base SEC exception."""


class FilingNotFoundError(SECError):
    pass


class InvalidCIKError(SECError):
    pass


class SECRequestError(SECError):
    pass


class ProviderError(DynamicRiskError):
    """Base provider exception."""


class DocumentError(DynamicRiskError):
    """Base document exception."""


class DocumentDownloadError(DocumentError):
    pass


class DocumentStorageError(DocumentError):
    pass


class ResearchError(DynamicRiskError):
    """Base research pipeline exception."""


class EmbeddingError(ResearchError):
    pass


class VectorStoreError(ResearchError):
    pass


class ParsingError(ResearchError):
    pass


class LLMError(DynamicRiskError):
    """Base LLM exception."""


class LLMAuthenticationError(LLMError):
    pass


class LLMRateLimitError(LLMError):
    pass


class LLMTimeoutError(LLMError):
    pass


class LLMResponseParseError(LLMError):
    pass


class LLMProviderError(LLMError):
    pass