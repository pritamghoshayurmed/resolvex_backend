from functools import lru_cache
from typing import Annotated

from fastapi import (
    APIRouter,
    BackgroundTasks,
    Depends,
    File,
    Form,
    HTTPException,
    Query,
    Response,
    UploadFile,
    status,
)
from sqlalchemy.ext.asyncio import AsyncSession

from core.database import get_db
from core.tenancy import get_current_org_id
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
from rag.schemas import (
    KnowledgeBaseCreate,
    KnowledgeBaseRead,
    KnowledgeBaseUpdate,
    KnowledgeChatRequest,
    KnowledgeChatResponse,
    KnowledgeDocumentRead,
    KnowledgeSearchRequest,
    KnowledgeSearchResponse,
)
from rag.service import KnowledgeService

router = APIRouter(prefix="/v1", tags=["rag"])

_ERROR_STATUS_MAP: dict[type[RAGError], int] = {
    KnowledgeBaseNotFoundError: status.HTTP_404_NOT_FOUND,
    DocumentNotFoundError: status.HTTP_404_NOT_FOUND,
    UnsupportedFileTypeError: status.HTTP_415_UNSUPPORTED_MEDIA_TYPE,
    DocumentParseError: status.HTTP_400_BAD_REQUEST,
    StorageError: status.HTTP_502_BAD_GATEWAY,
    EmbeddingError: status.HTTP_502_BAD_GATEWAY,
    VectorStoreError: status.HTTP_502_BAD_GATEWAY,
    LLMError: status.HTTP_502_BAD_GATEWAY,
}


def _to_http_exception(exc: RAGError) -> HTTPException:
    for err_type, code in _ERROR_STATUS_MAP.items():
        if isinstance(exc, err_type):
            return HTTPException(status_code=code, detail=str(exc))
    return HTTPException(status_code=status.HTTP_500_INTERNAL_SERVER_ERROR, detail=str(exc))


@lru_cache
def get_knowledge_service() -> KnowledgeService:
    """Return shared KnowledgeService instance."""
    return KnowledgeService()


DbDep = Annotated[AsyncSession, Depends(get_db)]
OrgDep = Annotated[str, Depends(get_current_org_id)]
ServiceDep = Annotated[KnowledgeService, Depends(get_knowledge_service)]


@router.post(
    "/knowledge-bases",
    response_model=KnowledgeBaseRead,
    status_code=status.HTTP_201_CREATED,
)
async def create_knowledge_base(
    payload: KnowledgeBaseCreate,
    db: DbDep,
    org_id: OrgDep,
    service: ServiceDep,
) -> KnowledgeBaseRead:
    """Create a new knowledge base for the current organization."""
    kb = await service.create_kb(db, org_id, payload)
    return KnowledgeBaseRead.model_validate(kb)


@router.get("/knowledge-bases", response_model=list[KnowledgeBaseRead])
async def list_knowledge_bases(
    db: DbDep,
    org_id: OrgDep,
    service: ServiceDep,
) -> list[KnowledgeBaseRead]:
    """List all knowledge bases in the current organization."""
    items = await service.list_kbs(db, org_id)
    return [KnowledgeBaseRead.model_validate(item) for item in items]


@router.get("/knowledge-bases/{kb_id}", response_model=KnowledgeBaseRead)
async def get_knowledge_base(
    kb_id: str,
    db: DbDep,
    org_id: OrgDep,
    service: ServiceDep,
) -> KnowledgeBaseRead:
    """Retrieve a single knowledge base by ID."""
    try:
        kb = await service.get_kb(db, org_id, kb_id)
    except RAGError as exc:
        raise _to_http_exception(exc) from exc
    return KnowledgeBaseRead.model_validate(kb)


@router.patch("/knowledge-bases/{kb_id}", response_model=KnowledgeBaseRead)
async def update_knowledge_base(
    kb_id: str,
    payload: KnowledgeBaseUpdate,
    db: DbDep,
    org_id: OrgDep,
    service: ServiceDep,
) -> KnowledgeBaseRead:
    """Update a knowledge base's name, description, or status."""
    try:
        kb = await service.update_kb(db, org_id, kb_id, payload)
    except RAGError as exc:
        raise _to_http_exception(exc) from exc
    return KnowledgeBaseRead.model_validate(kb)


@router.delete("/knowledge-bases/{kb_id}", status_code=status.HTTP_204_NO_CONTENT)
async def delete_knowledge_base(
    kb_id: str,
    db: DbDep,
    org_id: OrgDep,
    service: ServiceDep,
) -> Response:
    """Delete a knowledge base along with its documents, S3 files, and S3 vectors."""
    try:
        await service.delete_kb(db, org_id, kb_id)
    except RAGError as exc:
        raise _to_http_exception(exc) from exc
    return Response(status_code=status.HTTP_204_NO_CONTENT)


@router.post(
    "/knowledge-bases/{kb_id}/documents",
    response_model=KnowledgeDocumentRead,
    status_code=status.HTTP_202_ACCEPTED,
)
async def upload_document(
    kb_id: str,
    background_tasks: BackgroundTasks,
    db: DbDep,
    org_id: OrgDep,
    service: ServiceDep,
    file: Annotated[UploadFile, File(...)],
    title: Annotated[str | None, Form()] = None,
    source_type: Annotated[str | None, Form()] = None,
    sync: Annotated[bool, Query(description="Run ingestion inline instead of in background")] = False,
) -> KnowledgeDocumentRead:
    """Upload a document (.pdf, .docx, .xls, .xlsx, .txt) and queue RAG indexing."""
    filename = file.filename or "upload.txt"
    data = await file.read()

    try:
        doc = await service.prepare_upload(
            db,
            org_id=org_id,
            kb_id=kb_id,
            filename=filename,
            data=data,
            mime_type=file.content_type,
            title=title,
            source_type_override=source_type,
        )
    except RAGError as exc:
        raise _to_http_exception(exc) from exc

    if sync:
        await service.process_document_ingestion(
            doc_id=doc.id,
            org_id=org_id,
            filename=filename,
            data=data,
            mime_type=file.content_type,
        )
        await db.refresh(doc)
    else:
        background_tasks.add_task(
            service.process_document_ingestion,
            doc_id=doc.id,
            org_id=org_id,
            filename=filename,
            data=data,
            mime_type=file.content_type,
        )

    return KnowledgeDocumentRead.model_validate(doc)


@router.get("/knowledge-bases/{kb_id}/documents", response_model=list[KnowledgeDocumentRead])
async def list_documents(
    kb_id: str,
    db: DbDep,
    org_id: OrgDep,
    service: ServiceDep,
) -> list[KnowledgeDocumentRead]:
    """List all documents inside a knowledge base."""
    try:
        docs = await service.list_documents(db, org_id, kb_id)
    except RAGError as exc:
        raise _to_http_exception(exc) from exc
    return [KnowledgeDocumentRead.model_validate(doc) for doc in docs]


@router.get("/documents/{doc_id}", response_model=KnowledgeDocumentRead)
async def get_document(
    doc_id: str,
    db: DbDep,
    org_id: OrgDep,
    service: ServiceDep,
) -> KnowledgeDocumentRead:
    """Get metadata and indexing status for a single document."""
    try:
        doc = await service.get_document(db, org_id, doc_id)
    except RAGError as exc:
        raise _to_http_exception(exc) from exc
    return KnowledgeDocumentRead.model_validate(doc)


@router.post(
    "/documents/{doc_id}/reindex",
    response_model=KnowledgeDocumentRead,
    status_code=status.HTTP_202_ACCEPTED,
)
async def reindex_document(
    doc_id: str,
    background_tasks: BackgroundTasks,
    db: DbDep,
    org_id: OrgDep,
    service: ServiceDep,
    sync: Annotated[bool, Query(description="Run reindex inline instead of in background")] = False,
) -> KnowledgeDocumentRead:
    """Re-download the raw file from S3 and re-index all chunks into S3 Vectors."""
    try:
        doc, raw_bytes, filename = await service.prepare_reindex(db, org_id=org_id, doc_id=doc_id)
    except RAGError as exc:
        raise _to_http_exception(exc) from exc

    if sync:
        await service.process_document_ingestion(
            doc_id=doc.id,
            org_id=org_id,
            filename=filename,
            data=raw_bytes,
            mime_type=doc.mime_type,
        )
        await db.refresh(doc)
    else:
        background_tasks.add_task(
            service.process_document_ingestion,
            doc_id=doc.id,
            org_id=org_id,
            filename=filename,
            data=raw_bytes,
            mime_type=doc.mime_type,
        )

    return KnowledgeDocumentRead.model_validate(doc)


@router.delete("/documents/{doc_id}", status_code=status.HTTP_204_NO_CONTENT)
async def delete_document(
    doc_id: str,
    db: DbDep,
    org_id: OrgDep,
    service: ServiceDep,
) -> Response:
    """Delete a document from Neon PostgreSQL, Amazon S3, and Amazon S3 Vectors."""
    try:
        await service.delete_document(db, org_id, doc_id)
    except RAGError as exc:
        raise _to_http_exception(exc) from exc
    return Response(status_code=status.HTTP_204_NO_CONTENT)


@router.post("/knowledge-bases/{kb_id}/search", response_model=KnowledgeSearchResponse)
async def search_knowledge_base(
    kb_id: str,
    payload: KnowledgeSearchRequest,
    db: DbDep,
    org_id: OrgDep,
    service: ServiceDep,
) -> KnowledgeSearchResponse:
    """Run semantic similarity search against one or more knowledge bases."""
    try:
        return await service.search_kb(db, org_id=org_id, kb_id=kb_id, payload=payload)
    except RAGError as exc:
        raise _to_http_exception(exc) from exc


@router.post("/knowledge-bases/{kb_id}/chat", response_model=KnowledgeChatResponse)
async def chat_knowledge_base(
    kb_id: str,
    payload: KnowledgeChatRequest,
    db: DbDep,
    org_id: OrgDep,
    service: ServiceDep,
) -> KnowledgeChatResponse:
    """Run grounded RAG test chat using S3 Vectors retrieval and OpenRouter LLM."""
    try:
        return await service.chat_with_kb(db, org_id=org_id, kb_id=kb_id, payload=payload)
    except RAGError as exc:
        raise _to_http_exception(exc) from exc
