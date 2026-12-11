from collections.abc import AsyncGenerator, Sequence
from dataclasses import dataclass

import pytest
from httpx import ASGITransport, AsyncClient
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker, create_async_engine

from core.config import Settings
from core.database import Base, get_db
from main import app
from rag.chat import BaseChatLLM
from rag.embeddings import BaseEmbedder
from rag.pipeline import RAGPipeline
from rag.router import get_knowledge_service
from rag.schemas import DocumentChunk, KnowledgeSearchHit
from rag.service import KnowledgeService
from rag.storage import BaseObjectStorage
from rag.vector_store import BaseVectorStore


class InMemoryStorage(BaseObjectStorage):
    def __init__(self) -> None:
        self.objects: dict[str, bytes] = {}

    def upload_bytes(self, key: str, data: bytes, content_type: str | None = None) -> str:
        uri = f"s3://test-bucket/{key}"
        self.objects[uri] = data
        return uri

    def download_bytes(self, uri_or_key: str) -> bytes:
        return self.objects[uri_or_key]

    def delete_object(self, uri_or_key: str) -> None:
        self.objects.pop(uri_or_key, None)


class DeterministicEmbedder(BaseEmbedder):
    @property
    def model_id(self) -> str:
        return "cohere.embed-v4:0"

    @property
    def dimension(self) -> int:
        return 4

    def embed_documents(self, texts: Sequence[str]) -> list[list[float]]:
        return [self._vec(t) for t in texts]

    def embed_query(self, text: str) -> list[float]:
        return self._vec(text)

    @staticmethod
    def _vec(text: str) -> list[float]:
        lower = text.lower()
        return [
            1.0 if "refund" in lower or "return" in lower else 0.0,
            1.0 if "warranty" in lower else 0.0,
            1.0 if "shipping" in lower else 0.0,
            0.5,
        ]


@dataclass
class _StoredVector:
    key: str
    org_id: str
    kb_id: str
    document_id: str
    chunk_index: int
    text: str
    title: str
    source_uri: str | None
    vector: list[float]


class InMemoryVectorStore(BaseVectorStore):
    def __init__(self) -> None:
        self.index_ensured = False
        self.records: dict[str, _StoredVector] = {}

    def ensure_index(self) -> None:
        self.index_ensured = True

    def upsert_chunks(
        self,
        *,
        org_id: str,
        kb_id: str,
        document_id: str,
        title: str,
        source_uri: str | None,
        chunks: Sequence[DocumentChunk],
        embeddings: Sequence[Sequence[float]],
    ) -> list[str]:
        keys: list[str] = []
        for chunk, emb in zip(chunks, embeddings, strict=True):
            key = self.build_vector_key(document_id, chunk.chunk_index)
            self.records[key] = _StoredVector(
                key=key,
                org_id=org_id,
                kb_id=kb_id,
                document_id=document_id,
                chunk_index=chunk.chunk_index,
                text=chunk.text,
                title=title,
                source_uri=source_uri,
                vector=list(emb),
            )
            keys.append(key)
        return keys

    def query(
        self,
        *,
        query_vector: Sequence[float],
        org_id: str,
        kb_ids: Sequence[str],
        top_k: int = 5,
        min_score: float = 0.0,
    ) -> list[KnowledgeSearchHit]:
        hits: list[KnowledgeSearchHit] = []
        for rec in self.records.values():
            if rec.org_id != org_id or rec.kb_id not in kb_ids:
                continue
            dot = sum(a * b for a, b in zip(query_vector, rec.vector, strict=True))
            norm_a = sum(a * a for a in query_vector) ** 0.5
            norm_b = sum(b * b for b in rec.vector) ** 0.5
            score = dot / (norm_a * norm_b) if norm_a and norm_b else 0.0
            if score < min_score:
                continue
            hits.append(
                KnowledgeSearchHit(
                    text=rec.text,
                    score=score,
                    document_id=rec.document_id,
                    kb_id=rec.kb_id,
                    title=rec.title,
                    source_uri=rec.source_uri,
                    chunk_index=rec.chunk_index,
                )
            )
        hits.sort(key=lambda h: h.score or 0.0, reverse=True)
        return hits[:top_k]

    def delete_by_keys(self, keys: Sequence[str]) -> None:
        for key in keys:
            self.records.pop(key, None)


class FakeChatLLM(BaseChatLLM):
    def __init__(self) -> None:
        self.last_messages: list[dict[str, str]] = []

    @property
    def model_id(self) -> str:
        return "meta/muse-ember-1.1:free"

    async def agenerate(
        self,
        messages: Sequence[dict[str, str]],
        *,
        temperature: float = 0.2,
        max_tokens: int = 2048,
    ) -> str:
        self.last_messages = [dict(m) for m in messages]
        return "According to [1] Warranty Guide, manufacturing defects are covered for 2 years."


@pytest.mark.asyncio
async def test_rag_pipeline_ingest_retrieve_and_delete() -> None:
    store = InMemoryVectorStore()
    pipeline = RAGPipeline(
        embedder=DeterministicEmbedder(),
        vector_store=store,
        settings=Settings(rag_chunk_size=120, rag_chunk_overlap=20),
    )

    result = await pipeline.aingest_bytes(
        org_id="org-a",
        kb_id="kb-1",
        document_id="doc-1",
        title="faq.txt",
        filename="faq.txt",
        data=(
            b"Refund policy: Customers may request a full refund within 30 days.\n\n"
            b"Warranty coverage lasts 24 months on all hardware."
        ),
        source_uri="s3://bucket/org-a/kb-1/doc-1/faq.txt",
    )

    assert store.index_ensured is True
    assert result.source_type == "txt"
    assert result.chunk_count >= 1

    hits = await pipeline.aretrieve(
        query="How do I get a refund?",
        org_id="org-a",
        kb_ids=["kb-1"],
        top_k=3,
    )
    assert hits
    assert "refund" in hits[0].text.lower()

    # Cross-tenant isolation check
    other_org_hits = await pipeline.aretrieve(
        query="How do I get a refund?",
        org_id="org-b",
        kb_ids=["kb-1"],
    )
    assert other_org_hits == []

    await pipeline.adelete_document("doc-1", result.chunk_count)
    assert store.records == {}


@pytest.mark.asyncio
async def test_rag_api_end_to_end_lifecycle() -> None:
    engine = create_async_engine("sqlite+aiosqlite:///:memory:")
    async with engine.begin() as conn:
        await conn.run_sync(Base.metadata.create_all)

    session_factory = async_sessionmaker(bind=engine, class_=AsyncSession, expire_on_commit=False)
    storage = InMemoryStorage()
    store = InMemoryVectorStore()
    pipeline = RAGPipeline(
        embedder=DeterministicEmbedder(),
        vector_store=store,
        settings=Settings(rag_chunk_size=100, rag_chunk_overlap=20),
    )
    fake_llm = FakeChatLLM()
    service = KnowledgeService(
        pipeline=pipeline,
        storage=storage,
        llm=fake_llm,
        session_factory=session_factory,
        settings=Settings(embedding_model_id="cohere.embed-v4:0", embedding_dimensions=4),
    )

    async def override_get_db() -> AsyncGenerator[AsyncSession, None]:
        async with session_factory() as session:
            yield session

    app.dependency_overrides[get_db] = override_get_db
    app.dependency_overrides[get_knowledge_service] = lambda: service

    try:
        headers = {"X-Org-Id": "acme-org"}
        async with AsyncClient(
            transport=ASGITransport(app=app),
            base_url="http://testserver",
        ) as client:
            # 1. Create KB
            create_resp = await client.post(
                "/v1/knowledge-bases",
                json={"name": "Support KB", "description": "Help center docs"},
                headers=headers,
            )
            assert create_resp.status_code == 201
            kb = create_resp.json()
            kb_id = kb["id"]
            assert kb["org_id"] == "acme-org"

            # 2. Reject unsupported legacy .doc upload
            bad_upload = await client.post(
                f"/v1/knowledge-bases/{kb_id}/documents",
                files={"file": ("legacy.doc", b"binary", "application/msword")},
                headers=headers,
            )
            assert bad_upload.status_code == 415

            # 3. Upload valid .txt document inline (sync=true)
            upload_resp = await client.post(
                f"/v1/knowledge-bases/{kb_id}/documents?sync=true",
                files={
                    "file": (
                        "warranty.txt",
                        b"Warranty policy covers manufacturing defects for 2 years.",
                        "text/plain",
                    )
                },
                headers=headers,
            )
            assert upload_resp.status_code == 202
            doc = upload_resp.json()
            doc_id = doc["id"]
            assert doc["status"] == "indexed"
            assert doc["chunk_count"] == 1
            assert doc["source_uri"] in storage.objects

            # 4. Search KB
            search_resp = await client.post(
                f"/v1/knowledge-bases/{kb_id}/search",
                json={"query": "warranty coverage", "kb_ids": [kb_id], "top_k": 3, "min_score": 0.5},
                headers=headers,
            )
            assert search_resp.status_code == 200
            hits = search_resp.json()["hits"]
            assert len(hits) == 1
            assert "Warranty policy" in hits[0]["text"]
            assert hits[0]["document_id"] == doc_id

            # 4b. Test RAG Chat endpoint
            chat_resp = await client.post(
                f"/v1/knowledge-bases/{kb_id}/chat",
                json={"query": "How long is the warranty?", "kb_ids": [kb_id]},
                headers=headers,
            )
            assert chat_resp.status_code == 200
            chat_data = chat_resp.json()
            assert chat_data["model"] == "meta/muse-ember-1.1:free"
            assert "2 years" in chat_data["answer"]
            assert len(chat_data["hits"]) == 1
            assert "Warranty policy" in fake_llm.last_messages[0]["content"]

            # 5. Cross-tenant isolation: another org cannot read or search this KB
            forbidden_get = await client.get(
                f"/v1/knowledge-bases/{kb_id}",
                headers={"X-Org-Id": "other-org"},
            )
            assert forbidden_get.status_code == 404

            # 6. Reindex document inline
            reindex_resp = await client.post(
                f"/v1/documents/{doc_id}/reindex?sync=true",
                headers=headers,
            )
            assert reindex_resp.status_code == 202
            assert reindex_resp.json()["status"] == "indexed"

            # 7. Delete document removes DB row, S3 object, and vectors
            del_doc = await client.delete(f"/v1/documents/{doc_id}", headers=headers)
            assert del_doc.status_code == 204
            assert storage.objects == {}
            assert store.records == {}

            # 8. Delete KB
            del_kb = await client.delete(f"/v1/knowledge-bases/{kb_id}", headers=headers)
            assert del_kb.status_code == 204
    finally:
        app.dependency_overrides.clear()
        await engine.dispose()
