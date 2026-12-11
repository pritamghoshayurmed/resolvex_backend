import json
from io import BytesIO
from unittest.mock import MagicMock

import pytest
from botocore.exceptions import ClientError

from core.config import Settings
from rag.embeddings import BedrockCohereEmbedder, BedrockTitanEmbedder, create_embedder
from rag.exceptions import EmbeddingError, StorageError, VectorStoreError
from rag.schemas import DocumentChunk
from rag.storage import S3ObjectStorage
from rag.vector_store import S3VectorStore


def _client_error(code: str, operation: str = "Op") -> ClientError:
    return ClientError({"Error": {"Code": code, "Message": code}}, operation)


def test_s3_object_storage_upload_download_delete() -> None:
    mock_s3 = MagicMock()
    mock_s3.get_object.return_value = {"Body": BytesIO(b"pdf-bytes")}

    storage = S3ObjectStorage(bucket="resolvex-raw", client=mock_s3)
    key = storage.build_object_key("org-1", "kb-1", "doc-1", "../../policy manual.pdf")
    assert key == "org-1/kb-1/doc-1/policy_manual.pdf"

    uri = storage.upload_bytes(key, b"pdf-bytes", content_type="application/pdf")
    assert uri == "s3://resolvex-raw/org-1/kb-1/doc-1/policy_manual.pdf"
    mock_s3.put_object.assert_called_once_with(
        Bucket="resolvex-raw",
        Key=key,
        Body=b"pdf-bytes",
        ContentType="application/pdf",
    )

    assert storage.download_bytes(uri) == b"pdf-bytes"
    mock_s3.get_object.assert_called_once_with(Bucket="resolvex-raw", Key=key)

    storage.delete_object(uri)
    mock_s3.delete_object.assert_called_once_with(Bucket="resolvex-raw", Key=key)


def test_s3_object_storage_errors() -> None:
    with pytest.raises(StorageError):
        S3ObjectStorage(bucket="", client=MagicMock())

    mock_s3 = MagicMock()
    mock_s3.put_object.side_effect = _client_error("AccessDenied", "PutObject")
    storage = S3ObjectStorage(bucket="resolvex-raw", client=mock_s3)
    with pytest.raises(StorageError):
        storage.upload_bytes("k.txt", b"hello")


def test_bedrock_cohere_embedder_batches_and_query() -> None:
    mock_bedrock = MagicMock()

    def fake_invoke(**kwargs: object) -> dict[str, object]:
        body = json.loads(str(kwargs["body"]))
        count = len(body["texts"])
        dim = body["output_dimension"]
        vecs = [[0.25] * dim for _ in range(count)]
        return {"body": BytesIO(json.dumps({"embeddings": {"float": vecs}}).encode())}

    mock_bedrock.invoke_model.side_effect = fake_invoke

    embedder = BedrockCohereEmbedder(
        model_id="cohere.embed-v4:0",
        dimension=1024,
        batch_size=2,
        client=mock_bedrock,
    )

    doc_vecs = embedder.embed_documents(["chunk 1", "chunk 2", "chunk 3"])
    assert len(doc_vecs) == 3
    assert all(len(v) == 1024 for v in doc_vecs)
    assert mock_bedrock.invoke_model.call_count == 2

    first_payload = json.loads(mock_bedrock.invoke_model.call_args_list[0].kwargs["body"])
    assert first_payload["input_type"] == "search_document"
    assert first_payload["output_dimension"] == 1024
    assert first_payload["embedding_types"] == ["float"]

    query_vec = embedder.embed_query("What is the warranty?")
    assert len(query_vec) == 1024
    query_payload = json.loads(mock_bedrock.invoke_model.call_args_list[2].kwargs["body"])
    assert query_payload["input_type"] == "search_query"


def test_bedrock_cohere_embedder_validation_and_errors() -> None:
    with pytest.raises(ValueError):
        BedrockCohereEmbedder(dimension=768, client=MagicMock())

    mock_bedrock = MagicMock()
    mock_bedrock.invoke_model.side_effect = _client_error("ThrottlingException", "InvokeModel")
    embedder = BedrockCohereEmbedder(dimension=1024, client=mock_bedrock)

    with pytest.raises(EmbeddingError):
        embedder.embed_query("   ")
    with pytest.raises(EmbeddingError):
        embedder.embed_query("valid query")


def test_bedrock_titan_embedder_and_factory() -> None:
    mock_bedrock = MagicMock()

    def fake_invoke(**kwargs: object) -> dict[str, object]:
        body = json.loads(str(kwargs["body"]))
        dim = body["dimensions"]
        assert body["normalize"] is True
        return {"body": BytesIO(json.dumps({"embedding": [0.1] * dim}).encode())}

    mock_bedrock.invoke_model.side_effect = fake_invoke

    embedder = BedrockTitanEmbedder(
        model_id="amazon.titan-embed-text-v2:0",
        dimension=1024,
        client=mock_bedrock,
    )
    vecs = embedder.embed_documents(["doc one", "doc two"])
    assert len(vecs) == 2
    assert all(len(v) == 1024 for v in vecs)

    q_vec = embedder.embed_query("warranty")
    assert len(q_vec) == 1024
    assert mock_bedrock.invoke_model.call_count == 3

    titan_cfg = Settings(
        embedding_model_id="amazon.titan-embed-text-v2:0",
        aws_access_key_id="k",
        aws_secret_access_key="s",
    )
    assert isinstance(create_embedder(titan_cfg), BedrockTitanEmbedder)

    cohere_cfg = Settings(
        embedding_model_id="global.cohere.embed-v4:0",
        aws_access_key_id="k",
        aws_secret_access_key="s",
    )
    assert isinstance(create_embedder(cohere_cfg), BedrockCohereEmbedder)


def test_s3_vector_store_ensure_index_creates_missing_resources() -> None:
    mock_client = MagicMock()
    mock_client.get_vector_bucket.side_effect = _client_error("NotFoundException", "GetVectorBucket")
    mock_client.get_index.side_effect = _client_error("NotFoundException", "GetIndex")

    store = S3VectorStore(
        vector_bucket="resolvex-vectors",
        index_name="resolvex-kb-chunks",
        dimension=1024,
        client=mock_client,
    )
    store.ensure_index()

    mock_client.create_vector_bucket.assert_called_once_with(vectorBucketName="resolvex-vectors")
    mock_client.create_index.assert_called_once_with(
        vectorBucketName="resolvex-vectors",
        indexName="resolvex-kb-chunks",
        dataType="float32",
        dimension=1024,
        distanceMetric="cosine",
        metadataConfiguration={
            "nonFilterableMetadataKeys": ["text", "title", "source_uri"],
        },
    )


def test_s3_vector_store_upsert_query_and_delete() -> None:
    mock_client = MagicMock()
    mock_client.query_vectors.return_value = {
        "vectors": [
            {
                "key": "doc-1:0",
                "distance": 0.15,
                "metadata": {
                    "org_id": "org-1",
                    "kb_id": "kb-1",
                    "document_id": "doc-1",
                    "chunk_index": 0,
                    "text": "30 day return policy",
                    "title": "policy.pdf",
                    "source_uri": "s3://raw/policy.pdf",
                },
            },
            {
                "key": "doc-1:1",
                "distance": 0.80,
                "metadata": {
                    "org_id": "org-1",
                    "kb_id": "kb-1",
                    "document_id": "doc-1",
                    "chunk_index": 1,
                    "text": "unrelated footer",
                    "title": "policy.pdf",
                    "source_uri": "",
                },
            },
        ]
    }

    store = S3VectorStore(
        vector_bucket="resolvex-vectors",
        index_name="resolvex-kb-chunks",
        dimension=4,
        client=mock_client,
    )

    chunks = [
        DocumentChunk(chunk_index=0, text="30 day return policy"),
        DocumentChunk(chunk_index=1, text="unrelated footer"),
    ]
    keys = store.upsert_chunks(
        org_id="org-1",
        kb_id="kb-1",
        document_id="doc-1",
        title="policy.pdf",
        source_uri="s3://raw/policy.pdf",
        chunks=chunks,
        embeddings=[[0.1, 0.2, 0.3, 0.4], [0.5, 0.6, 0.7, 0.8]],
    )
    assert keys == ["doc-1:0", "doc-1:1"]
    mock_client.put_vectors.assert_called_once()

    hits = store.query(
        query_vector=[0.1, 0.2, 0.3, 0.4],
        org_id="org-1",
        kb_ids=["kb-1", "kb-2"],
        top_k=5,
        min_score=0.5,
    )
    assert len(hits) == 1
    assert hits[0].text == "30 day return policy"
    assert hits[0].score == pytest.approx(0.85)
    assert hits[0].chunk_index == 0

    call_kwargs = mock_client.query_vectors.call_args.kwargs
    assert call_kwargs["filter"] == {
        "$and": [
            {"org_id": {"$eq": "org-1"}},
            {"kb_id": {"$in": ["kb-1", "kb-2"]}},
        ]
    }

    store.delete_document_vectors("doc-1", 2)
    mock_client.delete_vectors.assert_called_once_with(
        vectorBucketName="resolvex-vectors",
        indexName="resolvex-kb-chunks",
        keys=["doc-1:0", "doc-1:1"],
    )


def test_s3_vector_store_validates_configuration_and_lengths() -> None:
    with pytest.raises(VectorStoreError):
        S3VectorStore(vector_bucket="", index_name="idx", client=MagicMock())

    store = S3VectorStore(vector_bucket="bkt", index_name="idx", client=MagicMock())
    with pytest.raises(VectorStoreError):
        store.upsert_chunks(
            org_id="org-1",
            kb_id="kb-1",
            document_id="doc-1",
            title="a.txt",
            source_uri=None,
            chunks=[DocumentChunk(chunk_index=0, text="hello")],
            embeddings=[],
        )
