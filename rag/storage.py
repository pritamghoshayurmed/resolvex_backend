import asyncio
import re
from abc import ABC, abstractmethod
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

from botocore.exceptions import BotoCoreError, ClientError

from core.config import Settings, get_settings
from rag.aws import create_boto3_client
from rag.exceptions import StorageError


def _sanitize_filename(filename: str) -> str:
    base = Path(filename).name.strip() or "document"
    cleaned = re.sub(r"[^A-Za-z0-9._-]+", "_", base)
    return cleaned[:180] or "document"


class BaseObjectStorage(ABC):
    """Abstract interface for raw document object storage."""

    @staticmethod
    def build_object_key(org_id: str, kb_id: str, document_id: str, filename: str) -> str:
        """Build a deterministic tenant-scoped object key for an uploaded file."""
        safe_name = _sanitize_filename(filename)
        return f"{org_id}/{kb_id}/{document_id}/{safe_name}"

    @abstractmethod
    def upload_bytes(self, key: str, data: bytes, content_type: str | None = None) -> str:
        """Store raw file bytes and return the canonical storage URI."""

    @abstractmethod
    def download_bytes(self, uri_or_key: str) -> bytes:
        """Fetch raw file bytes by URI or key."""

    @abstractmethod
    def delete_object(self, uri_or_key: str) -> None:
        """Delete a stored object by URI or key."""

    async def aupload_bytes(self, key: str, data: bytes, content_type: str | None = None) -> str:
        """Async wrapper around upload_bytes."""
        return await asyncio.to_thread(self.upload_bytes, key, data, content_type)

    async def adownload_bytes(self, uri_or_key: str) -> bytes:
        """Async wrapper around download_bytes."""
        return await asyncio.to_thread(self.download_bytes, uri_or_key)

    async def adelete_object(self, uri_or_key: str) -> None:
        """Async wrapper around delete_object."""
        await asyncio.to_thread(self.delete_object, uri_or_key)


class S3ObjectStorage(BaseObjectStorage):
    """Amazon S3 implementation for storing raw uploaded knowledge base files."""

    def __init__(
        self,
        bucket: str | None = None,
        client: Any | None = None,
        settings: Settings | None = None,
    ) -> None:
        cfg = settings or get_settings()
        self.bucket = (bucket if bucket is not None else cfg.s3_bucket).strip()
        if not self.bucket:
            raise StorageError("S3_BUCKET is not configured.")
        self._client = client or create_boto3_client("s3", cfg)

    def _resolve_bucket_and_key(self, uri_or_key: str) -> tuple[str, str]:
        if uri_or_key.startswith("s3://"):
            parsed = urlparse(uri_or_key)
            bucket = parsed.netloc or self.bucket
            key = parsed.path.lstrip("/")
            if not key:
                raise StorageError(f"Invalid S3 URI '{uri_or_key}'.")
            return bucket, key
        key = uri_or_key.lstrip("/")
        if not key:
            raise StorageError("Object key cannot be empty.")
        return self.bucket, key

    def upload_bytes(self, key: str, data: bytes, content_type: str | None = None) -> str:
        clean_key = key.lstrip("/")
        if not clean_key:
            raise StorageError("Object key cannot be empty.")
        put_kwargs: dict[str, Any] = {
            "Bucket": self.bucket,
            "Key": clean_key,
            "Body": data,
        }
        if content_type:
            put_kwargs["ContentType"] = content_type

        try:
            self._client.put_object(**put_kwargs)
        except (ClientError, BotoCoreError) as exc:
            raise StorageError(f"Failed to upload '{clean_key}' to S3: {exc}") from exc

        return f"s3://{self.bucket}/{clean_key}"

    def download_bytes(self, uri_or_key: str) -> bytes:
        bucket, key = self._resolve_bucket_and_key(uri_or_key)
        try:
            response = self._client.get_object(Bucket=bucket, Key=key)
            return response["Body"].read()
        except (ClientError, BotoCoreError, KeyError) as exc:
            raise StorageError(f"Failed to download 's3://{bucket}/{key}': {exc}") from exc

    def delete_object(self, uri_or_key: str) -> None:
        bucket, key = self._resolve_bucket_and_key(uri_or_key)
        try:
            self._client.delete_object(Bucket=bucket, Key=key)
        except (ClientError, BotoCoreError) as exc:
            raise StorageError(f"Failed to delete 's3://{bucket}/{key}': {exc}") from exc
