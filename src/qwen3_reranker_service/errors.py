"""Typed exceptions for the Qwen3 Reranker Service.

Maps internal exceptions to appropriate HTTP status codes.
"""

from typing import Any


class RerankerError(Exception):
    """Base exception for all reranker service errors."""

    status_code: int = 500
    error_code: str = "INTERNAL_ERROR"

    def __init__(self, message: str, details: dict[str, Any] | None = None) -> None:
        super().__init__(message)
        self.message = message
        self.details = details or {}

    def to_dict(self) -> dict[str, Any]:
        """Convert exception to JSON-serializable dict."""
        return {
            "error": self.error_code,
            "message": self.message,
            "details": self.details,
        }


class ConfigurationError(RerankerError):
    """Configuration or profile loading error."""

    status_code = 500
    error_code = "CONFIGURATION_ERROR"


class ModelNotLoadedError(RerankerError):
    """Model is not yet loaded or failed to load."""

    status_code = 503
    error_code = "MODEL_NOT_LOADED"


class ModelLoadError(RerankerError):
    """Failed to load the model."""

    status_code = 500
    error_code = "MODEL_LOAD_ERROR"


class WarmupError(RerankerError):
    """Warmup failed."""

    status_code = 503
    error_code = "WARMUP_ERROR"


class TokenizerError(RerankerError):
    """Tokenizer initialization or operation error."""

    status_code = 500
    error_code = "TOKENIZER_ERROR"


class InvalidTokenError(TokenizerError):
    """Yes/No token is not a single token in the vocabulary."""

    error_code = "INVALID_TOKEN"


class ValidationError(RerankerError):
    """Request validation failed."""

    status_code = 400
    error_code = "VALIDATION_ERROR"


class PayloadTooLargeError(RerankerError):
    """Request payload exceeds limits."""

    status_code = 413
    error_code = "PAYLOAD_TOO_LARGE"


class TooManyDocumentsError(ValidationError):
    """Too many documents in request."""

    error_code = "TOO_MANY_DOCUMENTS"


class QueryTooLongError(ValidationError):
    """Query exceeds maximum character length."""

    error_code = "QUERY_TOO_LONG"


class DocumentTooLongError(ValidationError):
    """A document exceeds maximum character length."""

    error_code = "DOCUMENT_TOO_LONG"


class EmptyDocumentsError(ValidationError):
    """Documents list is empty."""

    error_code = "EMPTY_DOCUMENTS"


class EmptyQueryError(ValidationError):
    """Query is empty."""

    error_code = "EMPTY_QUERY"


class ModelAliasNotAllowedError(ValidationError):
    """Request model alias is not allowed by configuration."""

    error_code = "MODEL_ALIAS_NOT_ALLOWED"


class ConcurrencyLimitError(RerankerError):
    """Too many concurrent requests."""

    status_code = 429
    error_code = "CONCURRENCY_LIMIT"


class ScoringError(RerankerError):
    """Error during scoring computation."""

    status_code = 500
    error_code = "SCORING_ERROR"
