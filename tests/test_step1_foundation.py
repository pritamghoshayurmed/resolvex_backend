from datetime import UTC, datetime

from core.database import normalize_async_database_url
from rag.models import KnowledgeBase, KnowledgeDocument
from rag.schemas import (
    DocumentChunk,
    DocumentStatus,
    KnowledgeBaseCreate,
    KnowledgeBaseRead,
    KnowledgeBaseStatus,
    KnowledgeDocumentRead,
)


def test_normalize_async_database_url_handles_neon_psql_snippet() -> None:
    raw = (
        "psql 'postgresql://user:pass@ep-cool-123.ap-southeast-1.aws.neon.tech/neondb"
        "?sslmode=require&channel_binding=require'"
    )
    normalized = normalize_async_database_url(raw)
    assert normalized == (
        "postgresql+asyncpg://user:pass@ep-cool-123.ap-southeast-1.aws.neon.tech/neondb"
        "?ssl=require"
    )


def test_rag_schemas_and_models_roundtrip() -> None:
    payload = KnowledgeBaseCreate(name="Support Docs", description="Product manuals")
    assert payload.name == "Support Docs"

    now = datetime.now(UTC)
    kb = KnowledgeBase(
        id="kb-1",
        org_id="org-1",
        name=payload.name,
        description=payload.description,
        status=KnowledgeBaseStatus.ACTIVE.value,
        embedding_model="cohere.embed-v4:0",
        embedding_dimensions=1024,
        created_at=now,
        updated_at=now,
    )
    kb_read = KnowledgeBaseRead.model_validate(kb)
    assert kb_read.embedding_model == "cohere.embed-v4:0"
    assert kb_read.embedding_dimensions == 1024

    doc = KnowledgeDocument(
        id="doc-1",
        org_id="org-1",
        kb_id="kb-1",
        title="manual.pdf",
        source_type="pdf",
        source_uri="s3://bucket/org-1/kb-1/doc-1/manual.pdf",
        mime_type="application/pdf",
        size_bytes=2048,
        status=DocumentStatus.PENDING.value,
        error=None,
        chunk_count=0,
        indexed_at=None,
        created_at=now,
    )
    doc_read = KnowledgeDocumentRead.model_validate(doc)
    assert doc_read.status == "pending"

    chunk = DocumentChunk(chunk_index=0, text="Hello world", metadata={"page": 1})
    assert chunk.chunk_index == 0
