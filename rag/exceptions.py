class RAGError(Exception):
    """Base exception for all RAG domain errors."""


class UnsupportedFileTypeError(RAGError):
    """Raised when an uploaded file extension or MIME type is not supported."""


class DocumentParseError(RAGError):
    """Raised when a document cannot be parsed or contains no extractable text."""


class EmbeddingError(RAGError):
    """Raised when embedding generation fails."""


class VectorStoreError(RAGError):
    """Raised when S3 Vectors upsert, query, or delete fails."""


class StorageError(RAGError):
    """Raised when raw object storage operations fail."""


class LLMError(RAGError):
    """Raised when the OpenRouter LLM chat completion fails."""


class KnowledgeBaseNotFoundError(RAGError):
    """Raised when a requested knowledge base does not exist in the organization."""


class DocumentNotFoundError(RAGError):
    """Raised when a requested knowledge document does not exist in the organization."""
