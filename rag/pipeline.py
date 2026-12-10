import asyncio
from collections.abc import Sequence
from dataclasses import dataclass

from core.config import Settings, get_settings
from rag.embeddings import BaseEmbedder, BedrockCohereEmbedder
from rag.exceptions import DocumentParseError
from rag.loaders import DocumentLoaderFactory
from rag.schemas import KnowledgeSearchHit
from rag.splitters import BaseTextSplitter, RecursiveTextSplitter
from rag.vector_store import BaseVectorStore, S3VectorStore


@dataclass(frozen=True, slots=True)
class IngestionResult:
    """Summary emitted after parsing, chunking, embedding, and indexing a document."""

    source_type: str
    chunk_count: int
    vector_keys: list[str]


class RAGPipeline:
    """Modular OOP pipeline coordinating document parsing, chunking, embedding, and retrieval."""

    def __init__(
        self,
        *,
        loader_factory: DocumentLoaderFactory | None = None,
        splitter: BaseTextSplitter | None = None,
        embedder: BaseEmbedder | None = None,
        vector_store: BaseVectorStore | None = None,
        settings: Settings | None = None,
    ) -> None:
        cfg = settings or get_settings()
        self.loader_factory = loader_factory or DocumentLoaderFactory()
        self.splitter = splitter or RecursiveTextSplitter(
            chunk_size=cfg.rag_chunk_size,
            chunk_overlap=cfg.rag_chunk_overlap,
        )
        self._embedder = embedder
        self._vector_store = vector_store
        self._settings = cfg

    @property
    def embedder(self) -> BaseEmbedder:
        """Lazily construct the default Bedrock Cohere embedder when needed."""
        if self._embedder is None:
            self._embedder = BedrockCohereEmbedder(settings=self._settings)
        return self._embedder

    @property
    def vector_store(self) -> BaseVectorStore:
        """Lazily construct the default S3 Vector store when needed."""
        if self._vector_store is None:
            self._vector_store = S3VectorStore(settings=self._settings)
        return self._vector_store

    def validate_file(self, filename: str, mime_type: str | None = None) -> str:
        """Validate that the file format is supported and return its canonical source_type."""
        loader = self.loader_factory.get_loader(filename, mime_type=mime_type)
        return loader.source_type

    async def aingest_bytes(
        self,
        *,
        org_id: str,
        kb_id: str,
        document_id: str,
        title: str,
        filename: str,
        data: bytes,
        source_uri: str | None = None,
        mime_type: str | None = None,
    ) -> IngestionResult:
        """Parse, split, embed, and upsert document bytes into the vector store."""
        source_type, sections = await asyncio.to_thread(
            self.loader_factory.load,
            data,
            filename,
            mime_type,
        )
        chunks = await asyncio.to_thread(self.splitter.split, sections)
        if not chunks:
            raise DocumentParseError(f"No non-empty chunks produced from '{filename}'.")

        embeddings = await self.embedder.aembed_documents([chunk.text for chunk in chunks])
        await self.vector_store.aensure_index()
        vector_keys = await self.vector_store.aupsert_chunks(
            org_id=org_id,
            kb_id=kb_id,
            document_id=document_id,
            title=title,
            source_uri=source_uri,
            chunks=chunks,
            embeddings=embeddings,
        )
        return IngestionResult(
            source_type=source_type,
            chunk_count=len(chunks),
            vector_keys=vector_keys,
        )

    async def aretrieve(
        self,
        *,
        query: str,
        org_id: str,
        kb_ids: Sequence[str],
        top_k: int = 5,
        min_score: float = 0.0,
    ) -> list[KnowledgeSearchHit]:
        """Embed a user query and retrieve matching chunks across one or more KBs."""
        if not kb_ids:
            return []
        query_vector = await self.embedder.aembed_query(query)
        return await self.vector_store.aquery(
            query_vector=query_vector,
            org_id=org_id,
            kb_ids=kb_ids,
            top_k=top_k,
            min_score=min_score,
        )

    async def adelete_document(self, document_id: str, chunk_count: int) -> None:
        """Remove all indexed vector chunks associated with a document."""
        await self.vector_store.adelete_document_vectors(document_id, chunk_count)
