import asyncio
from abc import ABC, abstractmethod
from collections.abc import Sequence
from typing import Any, ClassVar

from botocore.exceptions import BotoCoreError, ClientError

from core.config import Settings, get_settings
from rag.aws import create_boto3_client
from rag.exceptions import VectorStoreError
from rag.schemas import DocumentChunk, KnowledgeSearchHit


class BaseVectorStore(ABC):
    """Abstract interface for multi-tenant vector storage and similarity retrieval."""

    @staticmethod
    def build_vector_key(document_id: str, chunk_index: int) -> str:
        """Build a deterministic vector key for a document chunk."""
        return f"{document_id}:{chunk_index}"

    @abstractmethod
    def ensure_index(self) -> None:
        """Create backing vector storage/index resources if they do not exist."""

    @abstractmethod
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
        """Upsert chunk embeddings with tenant and document metadata, returning vector keys."""

    @abstractmethod
    def query(
        self,
        *,
        query_vector: Sequence[float],
        org_id: str,
        kb_ids: Sequence[str],
        top_k: int = 5,
        min_score: float = 0.0,
    ) -> list[KnowledgeSearchHit]:
        """Query top-k similar chunks filtered by org_id and kb_ids."""

    @abstractmethod
    def delete_by_keys(self, keys: Sequence[str]) -> None:
        """Delete vectors by their keys."""

    def delete_document_vectors(self, document_id: str, chunk_count: int) -> None:
        """Delete all deterministic chunk vectors belonging to a document."""
        if chunk_count <= 0:
            return
        keys = [self.build_vector_key(document_id, idx) for idx in range(chunk_count)]
        self.delete_by_keys(keys)

    async def aensure_index(self) -> None:
        """Async wrapper around ensure_index."""
        await asyncio.to_thread(self.ensure_index)

    async def aupsert_chunks(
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
        """Async wrapper around upsert_chunks."""
        return await asyncio.to_thread(
            self.upsert_chunks,
            org_id=org_id,
            kb_id=kb_id,
            document_id=document_id,
            title=title,
            source_uri=source_uri,
            chunks=chunks,
            embeddings=embeddings,
        )

    async def aquery(
        self,
        *,
        query_vector: Sequence[float],
        org_id: str,
        kb_ids: Sequence[str],
        top_k: int = 5,
        min_score: float = 0.0,
    ) -> list[KnowledgeSearchHit]:
        """Async wrapper around query."""
        return await asyncio.to_thread(
            self.query,
            query_vector=query_vector,
            org_id=org_id,
            kb_ids=kb_ids,
            top_k=top_k,
            min_score=min_score,
        )

    async def adelete_by_keys(self, keys: Sequence[str]) -> None:
        """Async wrapper around delete_by_keys."""
        await asyncio.to_thread(self.delete_by_keys, keys)

    async def adelete_document_vectors(self, document_id: str, chunk_count: int) -> None:
        """Async wrapper around delete_document_vectors."""
        await asyncio.to_thread(self.delete_document_vectors, document_id, chunk_count)


class S3VectorStore(BaseVectorStore):
    """Amazon S3 Vectors backend using one shared multi-tenant index."""

    MAX_BATCH_SIZE: ClassVar[int] = 500
    NON_FILTERABLE_METADATA_KEYS: ClassVar[tuple[str, ...]] = ("text", "title", "source_uri")

    def __init__(
        self,
        vector_bucket: str | None = None,
        index_name: str | None = None,
        dimension: int | None = None,
        client: Any | None = None,
        settings: Settings | None = None,
    ) -> None:
        cfg = settings or get_settings()
        self.vector_bucket = (
            vector_bucket if vector_bucket is not None else cfg.s3_vector_bucket
        ).strip()
        self.index_name = (index_name if index_name is not None else cfg.s3_vector_index).strip()
        self.dimension = dimension if dimension is not None else cfg.embedding_dimensions
        if not self.vector_bucket:
            raise VectorStoreError("S3_VECTOR_BUCKET is not configured.")
        if not self.index_name:
            raise VectorStoreError("S3_VECTOR_INDEX is not configured.")
        self._client = client or create_boto3_client("s3vectors", cfg)

    @staticmethod
    def _is_not_found(exc: ClientError) -> bool:
        code = exc.response.get("Error", {}).get("Code", "")
        return code in {"NotFoundException", "ResourceNotFoundException", "404"}

    def ensure_index(self) -> None:
        try:
            self._client.get_vector_bucket(vectorBucketName=self.vector_bucket)
        except ClientError as exc:
            if not self._is_not_found(exc):
                raise VectorStoreError(
                    f"Failed to check S3 vector bucket '{self.vector_bucket}': {exc}"
                ) from exc
            try:
                self._client.create_vector_bucket(vectorBucketName=self.vector_bucket)
            except (ClientError, BotoCoreError) as create_exc:
                raise VectorStoreError(
                    f"Failed to create S3 vector bucket '{self.vector_bucket}': {create_exc}"
                ) from create_exc
        except BotoCoreError as exc:
            raise VectorStoreError(
                f"Failed to check S3 vector bucket '{self.vector_bucket}': {exc}"
            ) from exc

        try:
            self._client.get_index(
                vectorBucketName=self.vector_bucket,
                indexName=self.index_name,
            )
        except ClientError as exc:
            if not self._is_not_found(exc):
                raise VectorStoreError(
                    f"Failed to check S3 vector index '{self.index_name}': {exc}"
                ) from exc
            try:
                self._client.create_index(
                    vectorBucketName=self.vector_bucket,
                    indexName=self.index_name,
                    dataType="float32",
                    dimension=self.dimension,
                    distanceMetric="cosine",
                    metadataConfiguration={
                        "nonFilterableMetadataKeys": list(self.NON_FILTERABLE_METADATA_KEYS)
                    },
                )
            except (ClientError, BotoCoreError) as create_exc:
                raise VectorStoreError(
                    f"Failed to create S3 vector index '{self.index_name}': {create_exc}"
                ) from create_exc
        except BotoCoreError as exc:
            raise VectorStoreError(
                f"Failed to check S3 vector index '{self.index_name}': {exc}"
            ) from exc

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
        if len(chunks) != len(embeddings):
            raise VectorStoreError(
                f"Chunk count ({len(chunks)}) does not match embedding count ({len(embeddings)})."
            )
        if not chunks:
            return []

        records: list[dict[str, Any]] = []
        keys: list[str] = []
        for chunk, vec in zip(chunks, embeddings, strict=True):
            key = self.build_vector_key(document_id, chunk.chunk_index)
            keys.append(key)
            records.append(
                {
                    "key": key,
                    "data": {"float32": [float(v) for v in vec]},
                    "metadata": {
                        "org_id": org_id,
                        "kb_id": kb_id,
                        "document_id": document_id,
                        "chunk_index": chunk.chunk_index,
                        "text": chunk.text,
                        "title": title,
                        "source_uri": source_uri or "",
                    },
                }
            )

        for start in range(0, len(records), self.MAX_BATCH_SIZE):
            batch = records[start : start + self.MAX_BATCH_SIZE]
            try:
                self._client.put_vectors(
                    vectorBucketName=self.vector_bucket,
                    indexName=self.index_name,
                    vectors=batch,
                )
            except (ClientError, BotoCoreError) as exc:
                raise VectorStoreError(f"Failed to upsert vectors to S3 Vectors: {exc}") from exc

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
        if not kb_ids:
            return []

        kb_filter: dict[str, Any]
        if len(kb_ids) == 1:
            kb_filter = {"kb_id": {"$eq": kb_ids[0]}}
        else:
            kb_filter = {"kb_id": {"$in": list(kb_ids)}}

        metadata_filter = {"$and": [{"org_id": {"$eq": org_id}}, kb_filter]}

        try:
            response = self._client.query_vectors(
                vectorBucketName=self.vector_bucket,
                indexName=self.index_name,
                topK=top_k,
                queryVector={"float32": [float(v) for v in query_vector]},
                filter=metadata_filter,
                returnMetadata=True,
                returnDistance=True,
            )
        except (ClientError, BotoCoreError) as exc:
            raise VectorStoreError(f"S3 Vectors query failed: {exc}") from exc

        hits: list[KnowledgeSearchHit] = []
        for item in response.get("vectors", []):
            metadata = item.get("metadata") or {}
            score = self._compute_similarity_score(item)
            if score is not None and score < min_score:
                continue

            raw_chunk_idx = metadata.get("chunk_index")
            chunk_index = int(raw_chunk_idx) if isinstance(raw_chunk_idx, (int, float)) else None
            source_uri = metadata.get("source_uri") or None
            hits.append(
                KnowledgeSearchHit(
                    text=str(metadata.get("text", "")),
                    score=score,
                    document_id=metadata.get("document_id"),
                    kb_id=metadata.get("kb_id"),
                    title=metadata.get("title"),
                    source_uri=source_uri,
                    chunk_index=chunk_index,
                )
            )

        hits.sort(key=lambda hit: hit.score if hit.score is not None else -1.0, reverse=True)
        return hits

    def delete_by_keys(self, keys: Sequence[str]) -> None:
        if not keys:
            return
        key_list = list(keys)
        for start in range(0, len(key_list), self.MAX_BATCH_SIZE):
            batch = key_list[start : start + self.MAX_BATCH_SIZE]
            try:
                self._client.delete_vectors(
                    vectorBucketName=self.vector_bucket,
                    indexName=self.index_name,
                    keys=batch,
                )
            except (ClientError, BotoCoreError) as exc:
                raise VectorStoreError(f"Failed to delete vectors from S3 Vectors: {exc}") from exc

    @staticmethod
    def _compute_similarity_score(item: dict[str, Any]) -> float | None:
        scores = item.get("scores")
        if isinstance(scores, list) and scores:
            return float(scores[0])
        distance = item.get("distance")
        if distance is not None:
            return max(0.0, min(1.0, 1.0 - float(distance)))
        return None
