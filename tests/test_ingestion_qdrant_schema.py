from types import SimpleNamespace

import pytest
from qdrant_client.http import models

from src.ingestion.base import (
    IngestionSchemaError,
    IngestionStoreError,
    IngestionValidationError,
)
from src.ingestion.qdrant_store import QdrantIngestionStore


def collection_info(
    *,
    size=1536,
    distance=models.Distance.COSINE,
    owner_index=None,
):
    payload_schema = {}

    if owner_index is not None:
        payload_schema["owner_subject"] = SimpleNamespace(data_type=owner_index)

    return SimpleNamespace(
        config=SimpleNamespace(
            params=SimpleNamespace(
                vectors=models.VectorParams(
                    size=size,
                    distance=distance,
                )
            )
        ),
        payload_schema=payload_schema,
    )


class FakeQdrantClient:
    def __init__(
        self,
        *,
        exists=True,
        info=None,
        failure=None,
    ):
        self.exists = exists
        self.info = info or collection_info(owner_index=models.PayloadSchemaType.KEYWORD)
        self.failure = failure
        self.calls = []
        self.index_created = False

    def collection_exists(self, collection_name):
        self.calls.append(("collection_exists", collection_name))

        if self.failure == "exists":
            raise RuntimeError("synthetic backend detail")

        return self.exists

    def create_collection(
        self,
        *,
        collection_name,
        vectors_config,
    ):
        self.calls.append(
            (
                "create_collection",
                collection_name,
                vectors_config,
            )
        )

        if self.failure == "create":
            raise RuntimeError("synthetic backend detail")

        self.exists = True
        return True

    def get_collection(self, collection_name):
        self.calls.append(("get_collection", collection_name))

        if self.failure == "get":
            raise RuntimeError("synthetic backend detail")

        if self.index_created:
            return collection_info(owner_index=models.PayloadSchemaType.KEYWORD)

        return self.info

    def create_payload_index(
        self,
        *,
        collection_name,
        field_name,
        field_schema,
        wait,
    ):
        self.calls.append(
            (
                "create_payload_index",
                collection_name,
                field_name,
                field_schema,
                wait,
            )
        )

        if self.failure == "index":
            raise RuntimeError("synthetic backend detail")

        self.index_created = True
        return SimpleNamespace()


def store(client):
    return QdrantIngestionStore(
        client=client,
        collection_name="aios-rag",
        dimensions=1536,
        max_chunk_chars=12000,
        max_source_key_chars=512,
    )


def test_existing_valid_collection_requires_no_mutation():
    client = FakeQdrantClient()

    store(client).ensure_collection()

    names = [call[0] for call in client.calls]

    assert "create_collection" not in names
    assert "create_payload_index" not in names


def test_missing_collection_is_created_with_server_schema():
    client = FakeQdrantClient(
        exists=False,
        info=collection_info(),
    )

    store(client).ensure_collection()

    create_call = next(call for call in client.calls if call[0] == "create_collection")

    vectors = create_call[2]

    assert create_call[1] == "aios-rag"
    assert vectors.size == 1536
    assert vectors.distance == models.Distance.COSINE

    index_call = next(call for call in client.calls if call[0] == "create_payload_index")

    assert index_call[1] == "aios-rag"
    assert index_call[2] == "owner_subject"
    assert index_call[3] == models.PayloadSchemaType.KEYWORD
    assert index_call[4] is True


def test_missing_owner_index_is_created():
    client = FakeQdrantClient(info=collection_info())

    store(client).ensure_collection()

    assert client.index_created is True


@pytest.mark.parametrize(
    ("size", "distance"),
    (
        (768, models.Distance.COSINE),
        (1536, models.Distance.DOT),
    ),
)
def test_incompatible_vector_schema_fails_closed(
    size,
    distance,
):
    client = FakeQdrantClient(
        info=collection_info(
            size=size,
            distance=distance,
        )
    )

    with pytest.raises(
        IngestionSchemaError,
        match="^Ingestion collection schema is invalid\\.$",
    ):
        store(client).ensure_collection()

    assert client.index_created is False


def test_wrong_owner_index_type_fails_closed():
    client = FakeQdrantClient(info=collection_info(owner_index=models.PayloadSchemaType.TEXT))

    with pytest.raises(
        IngestionSchemaError,
        match="^Ingestion collection schema is invalid\\.$",
    ):
        store(client).ensure_collection()


@pytest.mark.parametrize(
    "failure",
    (
        "exists",
        "create",
        "get",
        "index",
    ),
)
def test_backend_failures_are_generic(
    failure,
):
    client = FakeQdrantClient(
        exists=(failure != "create"),
        info=collection_info(),
        failure=failure,
    )

    with pytest.raises(
        IngestionStoreError,
        match="^Ingestion collection operation failed\\.$",
    ) as exc_info:
        store(client).ensure_collection()

    assert "synthetic backend detail" not in str(exc_info.value)


@pytest.mark.parametrize(
    ("collection_name", "dimensions"),
    (
        ("", 1536),
        ("   ", 1536),
        ("aios-rag", 0),
        ("aios-rag", True),
    ),
)
def test_invalid_configuration_is_rejected(
    collection_name,
    dimensions,
):
    with pytest.raises(IngestionValidationError):
        QdrantIngestionStore(
            client=FakeQdrantClient(),
            collection_name=collection_name,
            dimensions=dimensions,
            max_chunk_chars=12000,
            max_source_key_chars=512,
        )
