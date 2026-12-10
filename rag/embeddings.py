import asyncio
import json
from abc import ABC, abstractmethod
from collections.abc import Sequence
from typing import Any, ClassVar

from botocore.exceptions import BotoCoreError, ClientError

from core.config import Settings, get_settings
from rag.aws import create_boto3_client
from rag.exceptions import EmbeddingError


class BaseEmbedder(ABC):
    """Abstract interface for text embedding providers."""

    @property
    @abstractmethod
    def model_id(self) -> str:
        """Identifier of the backing embedding model."""

    @property
    @abstractmethod
    def dimension(self) -> int:
        """Vector dimensionality emitted by this embedder."""

    @abstractmethod
    def embed_documents(self, texts: Sequence[str]) -> list[list[float]]:
        """Generate embeddings for a batch of corpus chunks."""

    @abstractmethod
    def embed_query(self, text: str) -> list[float]:
        """Generate a single embedding for a search query."""

    async def aembed_documents(self, texts: Sequence[str]) -> list[list[float]]:
        """Async wrapper around embed_documents."""
        return await asyncio.to_thread(self.embed_documents, texts)

    async def aembed_query(self, text: str) -> list[float]:
        """Async wrapper around embed_query."""
        return await asyncio.to_thread(self.embed_query, text)


class BedrockCohereEmbedder(BaseEmbedder):
    """AWS Bedrock Cohere Embed v4 (cohere.embed-v4:0) embedder."""

    VALID_DIMENSIONS: ClassVar[frozenset[int]] = frozenset({256, 512, 1024, 1536})
    MAX_BATCH_SIZE: ClassVar[int] = 96

    def __init__(
        self,
        model_id: str | None = None,
        dimension: int | None = None,
        batch_size: int = MAX_BATCH_SIZE,
        client: Any | None = None,
        settings: Settings | None = None,
    ) -> None:
        cfg = settings or get_settings()
        self._model_id = (model_id or cfg.embedding_model_id).strip()
        self._dimension = dimension if dimension is not None else cfg.embedding_dimensions
        if self._dimension not in self.VALID_DIMENSIONS:
            raise ValueError(
                f"Unsupported Cohere Embed v4 dimension {self._dimension}. "
                f"Choose one of {sorted(self.VALID_DIMENSIONS)}."
            )
        if batch_size <= 0 or batch_size > self.MAX_BATCH_SIZE:
            raise ValueError(f"batch_size must be between 1 and {self.MAX_BATCH_SIZE}.")
        self.batch_size = batch_size
        self._client = client or create_boto3_client("bedrock-runtime", cfg)

    @property
    def model_id(self) -> str:
        return self._model_id

    @property
    def dimension(self) -> int:
        return self._dimension

    def embed_documents(self, texts: Sequence[str]) -> list[list[float]]:
        if not texts:
            return []

        vectors: list[list[float]] = []
        for start in range(0, len(texts), self.batch_size):
            batch = list(texts[start : start + self.batch_size])
            vectors.extend(self._invoke(batch, input_type="search_document"))
        return vectors

    def embed_query(self, text: str) -> list[float]:
        cleaned = text.strip()
        if not cleaned:
            raise EmbeddingError("Search query text cannot be empty.")
        vectors = self._invoke([cleaned], input_type="search_query")
        return vectors[0]

    def _invoke(self, texts: list[str], *, input_type: str) -> list[list[float]]:
        if any(not item.strip() for item in texts):
            raise EmbeddingError("Cannot embed empty text items.")

        payload = {
            "texts": texts,
            "input_type": input_type,
            "output_dimension": self._dimension,
            "embedding_types": ["float"],
        }

        try:
            response = self._client.invoke_model(
                modelId=self._model_id,
                contentType="application/json",
                accept="application/json",
                body=json.dumps(payload),
            )
            raw_body = response["body"].read()
            body = json.loads(raw_body)
        except (ClientError, BotoCoreError, KeyError, json.JSONDecodeError) as exc:
            raise EmbeddingError(
                f"Bedrock embedding call failed for model '{self._model_id}': {exc}"
            ) from exc

        return self._extract_vectors(body, expected_count=len(texts))

    def _extract_vectors(self, body: dict[str, Any], *, expected_count: int) -> list[list[float]]:
        raw_embeddings = body.get("embeddings")
        if isinstance(raw_embeddings, dict):
            raw_vectors = raw_embeddings.get("float")
        else:
            raw_vectors = raw_embeddings

        if not isinstance(raw_vectors, list) or len(raw_vectors) != expected_count:
            raise EmbeddingError(
                f"Expected {expected_count} embeddings from Bedrock, got "
                f"{len(raw_vectors) if isinstance(raw_vectors, list) else type(raw_vectors).__name__}."
            )

        parsed: list[list[float]] = []
        for vec in raw_vectors:
            if not isinstance(vec, list) or len(vec) != self._dimension:
                got_len = len(vec) if isinstance(vec, list) else "invalid"
                raise EmbeddingError(
                    f"Expected embedding dimension {self._dimension}, got {got_len}."
                )
            parsed.append([float(v) for v in vec])
        return parsed
