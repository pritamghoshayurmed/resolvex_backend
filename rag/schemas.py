from datetime import datetime
from enum import StrEnum
from typing import Any

from pydantic import BaseModel, ConfigDict, Field


class KnowledgeBaseStatus(StrEnum):
    """Lifecycle states for a knowledge base."""

    ACTIVE = "active"
    ARCHIVED = "archived"


class DocumentStatus(StrEnum):
    """Ingestion states for a knowledge document."""

    PENDING = "pending"
    PROCESSING = "processing"
    INDEXED = "indexed"
    FAILED = "failed"


class LoadedSection(BaseModel):
    """Raw extracted text unit from a document loader (e.g., page, sheet, file)."""

    text: str
    metadata: dict[str, Any] = Field(default_factory=dict)


class DocumentChunk(BaseModel):
    """A single chunk ready for embedding and vector indexing."""

    chunk_index: int = Field(ge=0)
    text: str = Field(min_length=1)
    metadata: dict[str, Any] = Field(default_factory=dict)


class KnowledgeBaseCreate(BaseModel):
    """Payload to create a new knowledge base."""

    name: str = Field(min_length=1, max_length=160)
    description: str = Field(default="", max_length=1000)


class KnowledgeBaseUpdate(BaseModel):
    """Payload to update an existing knowledge base."""

    name: str | None = Field(default=None, min_length=1, max_length=160)
    description: str | None = Field(default=None, max_length=1000)
    status: KnowledgeBaseStatus | None = None


class KnowledgeBaseRead(BaseModel):
    """Serialized knowledge base returned by the API."""

    model_config = ConfigDict(from_attributes=True)

    id: str
    org_id: str
    name: str
    description: str
    status: str
    embedding_model: str
    embedding_dimensions: int
    created_at: datetime
    updated_at: datetime


class KnowledgeDocumentRead(BaseModel):
    """Serialized knowledge document returned by the API."""

    model_config = ConfigDict(from_attributes=True)

    id: str
    org_id: str
    kb_id: str
    title: str
    source_type: str
    source_uri: str | None
    mime_type: str | None
    size_bytes: int
    status: str
    error: str | None
    chunk_count: int
    indexed_at: datetime | None
    created_at: datetime


class KnowledgeSearchRequest(BaseModel):
    """Query payload for semantic search against one or more knowledge bases."""

    query: str = Field(min_length=1, max_length=4000)
    kb_ids: list[str] | None = None
    top_k: int = Field(default=5, ge=1, le=50)
    min_score: float = Field(default=0.0, ge=0.0, le=1.0)


class KnowledgeSearchHit(BaseModel):
    """Single retrieved chunk returned from S3 Vectors."""

    text: str
    score: float | None = None
    document_id: str | None = None
    kb_id: str | None = None
    title: str | None = None
    source_uri: str | None = None
    chunk_index: int | None = None


class KnowledgeSearchResponse(BaseModel):
    """Response envelope for knowledge base search."""

    query: str
    hits: list[KnowledgeSearchHit]


class ChatTurn(BaseModel):
    """Single message turn passed as conversation history to the RAG test chat."""

    role: str = Field(pattern="^(user|assistant)$")
    content: str = Field(min_length=1, max_length=8000)


class KnowledgeChatRequest(BaseModel):
    """Request payload for the RAG test chat window."""

    query: str = Field(min_length=1, max_length=4000)
    kb_ids: list[str] | None = None
    history: list[ChatTurn] = Field(default_factory=list, max_length=20)
    top_k: int = Field(default=5, ge=1, le=20)
    min_score: float = Field(default=0.2, ge=0.0, le=1.0)


class KnowledgeChatResponse(BaseModel):
    """Grounded answer and retrieved citations from the RAG test chat."""

    answer: str
    model: str
    hits: list[KnowledgeSearchHit]
