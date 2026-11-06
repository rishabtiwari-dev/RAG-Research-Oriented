"""Custom exception hierarchy for the RAG framework.

Using a dedicated exception module keeps error handling clean and consistent
across all layers. Callers can catch specific exception types from this module
instead of generic Python exceptions, which improves debuggability and allows
targeted error recovery in orchestration code.
"""


from typing import Optional


class RAGBaseException(Exception):
    """Root exception for all RAG framework errors.

    All custom exceptions inherit from this class so callers can catch
    framework-wide errors with a single except clause when needed.
    """


class DocumentLoadError(RAGBaseException):
    """Raised when a document cannot be loaded or parsed.

    Examples: file not found, corrupt PDF, unsupported format.
    """


class ChunkingError(RAGBaseException):
    """Raised when a document chunking operation fails.

    Examples: invalid chunk_size <= 0, invalid overlap >= chunk_size.
    """


class EmbeddingError(RAGBaseException):
    """Raised when embedding generation fails.

    Examples: model not found, batch encoding error, dimension mismatch.
    """


class VectorStoreError(RAGBaseException):
    """Raised when a vector store operation fails.

    Examples: collection creation failure, index corruption, search error.
    """


class RetrievalError(RAGBaseException):
    """Raised when a retrieval operation fails.

    Examples: empty query, downstream vector store error, timeout.
    """


class GenerationError(RAGBaseException):
    """Raised when an LLM generation call fails.

    Examples: API key missing, rate limit exceeded, malformed response.
    """


class QuotaExhaustedError(GenerationError):
    """Raised when hard or daily provider quota is exhausted (non-retryable).

    Examples: FreeTier 20 requests per day exhausted, credit balance depleted.
    """

    def __init__(
        self,
        message: str,
        quota_id: Optional[str] = None,
        retry_delay_seconds: Optional[float] = None,
    ) -> None:
        super().__init__(message)
        self.quota_id = quota_id
        self.retry_delay_seconds = retry_delay_seconds


class RateLimitExceededError(GenerationError):
    """Raised when transient rate limits (RPM / TPM) are exceeded.

    Retryable with bounded backoff if retry delay is reasonable.
    """

    def __init__(
        self,
        message: str,
        retry_delay_seconds: Optional[float] = None,
    ) -> None:
        super().__init__(message)
        self.retry_delay_seconds = retry_delay_seconds


class AuthenticationError(GenerationError):
    """Raised for authentication or permission failures (401, 403, invalid key). Non-retryable."""
    pass


class InvalidRequestError(GenerationError):
    """Raised for malformed requests (400, INVALID_ARGUMENT). Non-retryable."""
    pass


class TransientNetworkError(GenerationError):
    """Raised for transient server errors (500, 502, 503, 504) or network disconnects. Retryable."""
    pass


class AttemptCeilingExceededError(GenerationError):
    """Raised when an attempt budget ceiling is reached, preventing further outbound requests.

    Non-retryable within the current batch. Blocks outbound generation calls before dispatch.
    """

    def __init__(
        self,
        message: str = "Attempt budget ceiling reached; further outbound requests blocked.",
        max_attempts: Optional[int] = None,
        attempts_count: Optional[int] = None,
    ) -> None:
        super().__init__(message)
        self.max_attempts = max_attempts
        self.attempts_count = attempts_count


class ConfigurationError(RAGBaseException):
    """Raised when configuration is invalid or missing required keys.

    Examples: config.yaml not found, missing required field.
    """


class ConfigurationMismatchError(ConfigurationError):
    """Raised when attempting to resume a run with incompatible configuration or manifest."""
    pass


class RerankerError(RAGBaseException):
    """Root exception for all cross-encoder reranker errors."""
    pass


class RerankerLoadError(RerankerError):
    """Raised when a cross-encoder model cannot be loaded or initialized."""
    pass


class RerankerScoringError(RerankerError):
    """Raised when scoring fails or produces invalid/non-finite outputs."""
    pass


class SelectionError(RAGBaseException):
    """Raised when context selection fails or violates research constraints."""
    pass


class PairedSelectionError(SelectionError):
    """Raised when paired selection comparison violates pairing invariants."""
    pass
