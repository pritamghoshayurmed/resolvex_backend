"""Modular OOP RAG pipeline (loaders, splitters, embeddings, S3 Vectors store)."""

from rag.chat import BaseChatLLM, OpenRouterChatClient, RAGChatResponder
from rag.embeddings import (
    BaseEmbedder,
    BedrockCohereEmbedder,
    BedrockTitanEmbedder,
    create_embedder,
)
from rag.exceptions import (
    DocumentNotFoundError,
    DocumentParseError,
    EmbeddingError,
    KnowledgeBaseNotFoundError,
    LLMError,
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
    ChatTurn,
    DocumentChunk,
    DocumentStatus,
    KnowledgeBaseCreate,
    KnowledgeBaseRead,
    KnowledgeBaseStatus,
    KnowledgeBaseUpdate,
    KnowledgeChatRequest,
    KnowledgeChatResponse,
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
    "BaseChatLLM",
    "BaseDocumentLoader",
    "BaseEmbedder",
    "BaseObjectStorage",
    "BaseTextSplitter",
    "BaseVectorStore",
    "BedrockCohereEmbedder",
    "BedrockTitanEmbedder",
    "ChatTurn",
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
    "KnowledgeChatRequest",
    "KnowledgeChatResponse",
    "KnowledgeDocumentRead",
    "KnowledgeSearchHit",
    "KnowledgeSearchRequest",
    "KnowledgeSearchResponse",
    "KnowledgeService",
    "LLMError",
    "LoadedSection",
    "OpenRouterChatClient",
    "PdfLoader",
    "RAGChatResponder",
    "RAGError",
    "RAGPipeline",
    "RecursiveTextSplitter",
    "S3ObjectStorage",
    "S3VectorStore",
    "StorageError",
    "TextLoader",
    "UnsupportedFileTypeError",
    "VectorStoreError",
    "create_embedder",
    "router",
]
