"""Modular OOP RAG pipeline (loaders, splitters, embeddings, S3 Vectors store)."""

from rag.embeddings import BaseEmbedder, BedrockCohereEmbedder
from rag.exceptions import (
    DocumentNotFoundError,
    DocumentParseError,
    EmbeddingError,
    KnowledgeBaseNotFoundError,
    RAGError,
    StorageError,
    UnsupportedFileTypeError,
    VectorStoreError,
)
from rag.loaders import (
    BaseDocumentLoader,
    DocumentLoaderFactory,
    DocxLoader,
    ExcelLoader,
    PdfLoader,
    TextLoader,
)
from rag.pipeline import IngestionResult, RAGPipeline
from rag.router import router
from rag.schemas import (
    DocumentChunk,
    DocumentStatus,
    KnowledgeBaseCreate,
    KnowledgeBaseRead,
    KnowledgeBaseStatus,
    KnowledgeBaseUpdate,
    KnowledgeDocumentRead,
    KnowledgeSearchHit,
    KnowledgeSearchRequest,
    KnowledgeSearchResponse,
    LoadedSection,
)
from rag.service import KnowledgeService
from rag.splitters import BaseTextSplitter, RecursiveTextSplitter
from rag.storage import BaseObjectStorage, S3ObjectStorage
from rag.vector_store import BaseVectorStore, S3VectorStore

__all__ = [
    "BaseDocumentLoader",
    "BaseEmbedder",
    "BaseObjectStorage",
    "BaseTextSplitter",
    "BaseVectorStore",
    "BedrockCohereEmbedder",
    "DocumentChunk",
    "DocumentLoaderFactory",
    "DocumentNotFoundError",
    "DocumentParseError",
    "DocumentStatus",
    "DocxLoader",
    "EmbeddingError",
    "ExcelLoader",
    "IngestionResult",
    "KnowledgeBaseCreate",
    "KnowledgeBaseNotFoundError",
    "KnowledgeBaseRead",
    "KnowledgeBaseStatus",
    "KnowledgeBaseUpdate",
    "KnowledgeDocumentRead",
    "KnowledgeSearchHit",
    "KnowledgeSearchRequest",
    "KnowledgeSearchResponse",
    "KnowledgeService",
    "LoadedSection",
    "PdfLoader",
    "RAGError",
    "RAGPipeline",
    "RecursiveTextSplitter",
    "S3ObjectStorage",
    "S3VectorStore",
    "StorageError",
    "TextLoader",
    "UnsupportedFileTypeError",
    "VectorStoreError",
    "router",
]
