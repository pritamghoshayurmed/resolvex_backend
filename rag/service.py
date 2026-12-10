from collections.abc import Callable
from datetime import UTC, datetime
from pathlib import Path
from uuid import uuid4

from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from core.config import Settings, get_settings
from core.database import get_session_factory
from rag.exceptions import (
    DocumentNotFoundError,
    DocumentParseError,
    KnowledgeBaseNotFoundError,
    RAGError,
    StorageError,
)
from rag.models import KnowledgeBase, KnowledgeDocument
from rag.pipeline import RAGPipeline
from rag.schemas import (
    DocumentStatus,
    KnowledgeBaseCreate,
    KnowledgeBaseStatus,
    KnowledgeBaseUpdate,
    KnowledgeSearchRequest,
    KnowledgeSearchResponse,
)
from rag.storage import BaseObjectStorage, S3ObjectStorage


class KnowledgeService:
    """Application service managing Knowledge Bases, documents, S3 storage, and RAG ingestion."""

    def __init__(
        self,
        *,
        pipeline: RAGPipeline | None = None,
        storage: BaseObjectStorage | None = None,
        session_factory: Callable[[], AsyncSession] | None = None,
        settings: Settings | None = None,
    ) -> None:
        cfg = settings or get_settings()
        self._settings = cfg
        self.pipeline = pipeline or RAGPipeline(settings=cfg)
        self._storage = storage
        self._session_factory = session_factory

    @property
    def storage(self) -> BaseObjectStorage:
        """Lazily construct the default S3 raw object storage adapter."""
        if self._storage is None:
            self._storage = S3ObjectStorage(settings=self._settings)
        return self._storage

    def _get_session_factory(self) -> Callable[[], AsyncSession]:
        if self._session_factory is not None:
            return self._session_factory
        return get_session_factory()

    async def create_kb(
        self,
        db: AsyncSession,
        org_id: str,
        payload: KnowledgeBaseCreate,
    ) -> KnowledgeBase:
        """Create a new knowledge base for an organization."""
        kb = KnowledgeBase(
            org_id=org_id,
            name=payload.name.strip(),
            description=payload.description.strip(),
            status=KnowledgeBaseStatus.ACTIVE.value,
            embedding_model=self.pipeline.embedder.model_id
            if self.pipeline._embedder is not None
            else self._settings.embedding_model_id,
            embedding_dimensions=self.pipeline.embedder.dimension
            if self.pipeline._embedder is not None
            else self._settings.embedding_dimensions,
        )
        db.add(kb)
        await db.commit()
        await db.refresh(kb)
        return kb

    async def list_kbs(self, db: AsyncSession, org_id: str) -> list[KnowledgeBase]:
        """List all knowledge bases belonging to an organization."""
        stmt = (
            select(KnowledgeBase)
            .where(KnowledgeBase.org_id == org_id)
            .order_by(KnowledgeBase.created_at.desc())
        )
        result = await db.execute(stmt)
        return list(result.scalars().all())

    async def get_kb(self, db: AsyncSession, org_id: str, kb_id: str) -> KnowledgeBase:
        """Fetch an organization-scoped knowledge base or raise KnowledgeBaseNotFoundError."""
        stmt = select(KnowledgeBase).where(
            KnowledgeBase.id == kb_id,
            KnowledgeBase.org_id == org_id,
        )
        kb = (await db.execute(stmt)).scalar_one_or_none()
        if kb is None:
            raise KnowledgeBaseNotFoundError(f"Knowledge base '{kb_id}' not found.")
        return kb

    async def update_kb(
        self,
        db: AsyncSession,
        org_id: str,
        kb_id: str,
        payload: KnowledgeBaseUpdate,
    ) -> KnowledgeBase:
        """Update knowledge base metadata or status."""
        kb = await self.get_kb(db, org_id, kb_id)
        if payload.name is not None:
            kb.name = payload.name.strip()
        if payload.description is not None:
            kb.description = payload.description.strip()
        if payload.status is not None:
            kb.status = payload.status.value
        kb.updated_at = datetime.now(UTC)
        await db.commit()
        await db.refresh(kb)
        return kb

    async def delete_kb(self, db: AsyncSession, org_id: str, kb_id: str) -> None:
        """Delete a knowledge base and clean up all stored files and vectors."""
        kb = await self.get_kb(db, org_id, kb_id)
        docs = await self.list_documents(db, org_id, kb_id)
        for doc in docs:
            await self._cleanup_external_artifacts(doc)

        await db.delete(kb)
        await db.commit()

    async def list_documents(
        self,
        db: AsyncSession,
        org_id: str,
        kb_id: str,
    ) -> list[KnowledgeDocument]:
        """List documents inside an organization's knowledge base."""
        await self.get_kb(db, org_id, kb_id)
        stmt = (
            select(KnowledgeDocument)
            .where(
                KnowledgeDocument.kb_id == kb_id,
                KnowledgeDocument.org_id == org_id,
            )
            .order_by(KnowledgeDocument.created_at.desc())
        )
        result = await db.execute(stmt)
        return list(result.scalars().all())

    async def get_document(
        self,
        db: AsyncSession,
        org_id: str,
        doc_id: str,
    ) -> KnowledgeDocument:
        """Fetch an organization-scoped document or raise DocumentNotFoundError."""
        stmt = select(KnowledgeDocument).where(
            KnowledgeDocument.id == doc_id,
            KnowledgeDocument.org_id == org_id,
        )
        doc = (await db.execute(stmt)).scalar_one_or_none()
        if doc is None:
            raise DocumentNotFoundError(f"Document '{doc_id}' not found.")
        return doc

    async def prepare_upload(
        self,
        db: AsyncSession,
        *,
        org_id: str,
        kb_id: str,
        filename: str,
        data: bytes,
        mime_type: str | None = None,
    ) -> KnowledgeDocument:
        """Validate uploaded bytes, store raw file in S3, and create a pending DB record."""
        await self.get_kb(db, org_id, kb_id)
        if not data:
            raise DocumentParseError(f"Uploaded file '{filename}' is empty.")

        source_type = self.pipeline.validate_file(filename, mime_type=mime_type)
        doc_id = str(uuid4())
        object_key = self.storage.build_object_key(org_id, kb_id, doc_id, filename)
        source_uri = await self.storage.aupload_bytes(
            object_key,
            data,
            content_type=mime_type,
        )

        doc = KnowledgeDocument(
            id=doc_id,
            org_id=org_id,
            kb_id=kb_id,
            title=Path(filename).name or filename,
            source_type=source_type,
            source_uri=source_uri,
            mime_type=mime_type,
            size_bytes=len(data),
            status=DocumentStatus.PENDING.value,
            error=None,
            chunk_count=0,
            indexed_at=None,
        )
        db.add(doc)
        try:
            await db.commit()
        except Exception:
            await self.storage.adelete_object(source_uri)
            raise
        await db.refresh(doc)
        return doc

    async def process_document_ingestion(
        self,
        *,
        doc_id: str,
        org_id: str,
        filename: str,
        data: bytes,
        mime_type: str | None = None,
    ) -> None:
        """Run document parsing, chunking, embedding, and S3 Vectors indexing."""
        session_factory = self._get_session_factory()
        async with session_factory() as db:
            doc = await self.get_document(db, org_id, doc_id)
            doc.status = DocumentStatus.PROCESSING.value
            doc.error = None
            await db.commit()

            try:
                result = await self.pipeline.aingest_bytes(
                    org_id=org_id,
                    kb_id=doc.kb_id,
                    document_id=doc.id,
                    title=doc.title,
                    filename=filename,
                    data=data,
                    source_uri=doc.source_uri,
                    mime_type=mime_type or doc.mime_type,
                )
            except (RAGError, RuntimeError, ValueError) as exc:
                doc.status = DocumentStatus.FAILED.value
                doc.error = str(exc)[:1000]
                await db.commit()
                return

            doc.source_type = result.source_type
            doc.chunk_count = result.chunk_count
            doc.status = DocumentStatus.INDEXED.value
            doc.error = None
            doc.indexed_at = datetime.now(UTC)
            await db.commit()

    async def prepare_reindex(
        self,
        db: AsyncSession,
        *,
        org_id: str,
        doc_id: str,
    ) -> tuple[KnowledgeDocument, bytes]:
        """Download raw file from S3, clear old vectors, and reset status to pending."""
        doc = await self.get_document(db, org_id, doc_id)
        if not doc.source_uri:
            raise StorageError(f"Document '{doc_id}' has no source_uri in S3.")

        raw_bytes = await self.storage.adownload_bytes(doc.source_uri)
        if doc.chunk_count > 0:
            await self.pipeline.adelete_document(doc.id, doc.chunk_count)

        doc.status = DocumentStatus.PENDING.value
        doc.chunk_count = 0
        doc.error = None
        doc.indexed_at = None
        await db.commit()
        await db.refresh(doc)
        return doc, raw_bytes

    async def delete_document(self, db: AsyncSession, org_id: str, doc_id: str) -> None:
        """Delete a document's vectors, raw S3 file, and Neon DB row."""
        doc = await self.get_document(db, org_id, doc_id)
        await self._cleanup_external_artifacts(doc)
        await db.delete(doc)
        await db.commit()

    async def search_kb(
        self,
        db: AsyncSession,
        *,
        org_id: str,
        kb_id: str,
        payload: KnowledgeSearchRequest,
    ) -> KnowledgeSearchResponse:
        """Retrieve relevant chunks from a single knowledge base."""
        await self.get_kb(db, org_id, kb_id)
        hits = await self.pipeline.aretrieve(
            query=payload.query,
            org_id=org_id,
            kb_ids=[kb_id],
            top_k=payload.top_k,
            min_score=payload.min_score,
        )
        return KnowledgeSearchResponse(query=payload.query, hits=hits)

    async def _cleanup_external_artifacts(self, doc: KnowledgeDocument) -> None:
        if doc.chunk_count > 0:
            await self.pipeline.adelete_document(doc.id, doc.chunk_count)
        if doc.source_uri:
            await self.storage.adelete_object(doc.source_uri)
