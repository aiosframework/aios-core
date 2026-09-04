from types import SimpleNamespace

import pytest
from qdrant_client.http import models

from src.ingestion.base import (
    IngestionStoreError,
    IngestionValidationError,
)
from src.ingestion.qdrant_store import QdrantIngestionStore


def valid_info():
    return SimpleNamespace(
        config=SimpleNamespace(
            params=SimpleNamespace(
                vectors=models.VectorParams(
                    size=1536,
                    distance=models.Distance.COSINE,
                )
            )
        ),
        payload_schema={
            "owner_subject": SimpleNamespace(data_type=models.PayloadSchemaType.KEYWORD)
        },
    )


class FakeQdrantClient:
    def __init__(self, *, upsert_failure=False):
        self.calls = []
        self.upsert_failure = upsert_failure

    def collection_exists(self, collection_name):
        self.calls.append(("collection_exists", collection_name))
        return True

    def get_collection(self, collection_name):
        self.calls.append(("get_collection", collection_name))
        return valid_info()

    def upsert(
        self,
        *,
        collection_name,
        points,
        wait,
    ):
        self.calls.append(
            (
                "upsert",
                collection_name,
                points,
                wait,
            )
        )

        if self.upsert_failure:
            raise RuntimeError("synthetic backend detail")

        return SimpleNamespace()


def store(client):
    return QdrantIngestionStore(
        client=client,
        collection_name="aios-rag",
        dimensions=1536,
        max_chunk_chars=20,
        max_source_key_chars=10,
    )


def vector():
    return [0.1] * 1536


def test_upsert_writes_safe_normalized_payload():
    client = FakeQdrantClient()

    point_id = store(client).upsert_chunk(
        vector=vector(),
        owner_subject="  operator-a  ",
        source_key="  doc-1  ",
        text="  safe chunk  ",
    )

    call = next(item for item in client.calls if item[0] == "upsert")

    assert call[1] == "aios-rag"
    assert call[3] is True
    assert len(call[2]) == 1

    point = call[2][0]

    assert str(point.id) == point_id
    assert point.vector == vector()
    assert point.payload == {
        "owner_subject": "operator-a",
        "source_key": "doc-1",
        "text": "safe chunk",
    }


def test_point_id_is_deterministic():
    first = store(FakeQdrantClient()).upsert_chunk(
        vector=vector(),
        owner_subject="operator-a",
        source_key="doc-1",
        text="safe chunk",
    )

    second = store(FakeQdrantClient()).upsert_chunk(
        vector=vector(),
        owner_subject="operator-a",
        source_key="doc-1",
        text="safe chunk",
    )

    assert first == second


def test_point_id_is_owner_bound():
    first = store(FakeQdrantClient()).upsert_chunk(
        vector=vector(),
        owner_subject="operator-a",
        source_key="doc-1",
        text="safe chunk",
    )

    second = store(FakeQdrantClient()).upsert_chunk(
        vector=vector(),
        owner_subject="operator-b",
        source_key="doc-1",
        text="safe chunk",
    )

    assert first != second


@pytest.mark.parametrize(
    ("owner", "source", "text"),
    (
        ("", "doc-1", "safe"),
        ("operator", "", "safe"),
        ("operator", "x" * 11, "safe"),
        ("operator", "doc-1", ""),
        ("operator", "doc-1", "x" * 21),
    ),
)
def test_invalid_textual_inputs_fail_before_mutation(
    owner,
    source,
    text,
):
    client = FakeQdrantClient()

    with pytest.raises(IngestionValidationError):
        store(client).upsert_chunk(
            vector=vector(),
            owner_subject=owner,
            source_key=source,
            text=text,
        )

    assert client.calls == []


@pytest.mark.parametrize(
    "bad_vector",
    (
        [],
        [0.1] * 1535,
        [0.1] * 1537,
        [True] * 1536,
        [float("nan")] * 1536,
    ),
)
def test_invalid_vectors_fail_before_mutation(
    bad_vector,
):
    client = FakeQdrantClient()

    with pytest.raises(IngestionValidationError):
        store(client).upsert_chunk(
            vector=bad_vector,
            owner_subject="operator",
            source_key="doc-1",
            text="safe",
        )

    assert client.calls == []


def test_upsert_backend_failure_is_generic():
    client = FakeQdrantClient(upsert_failure=True)

    with pytest.raises(
        IngestionStoreError,
        match="^Ingestion upsert failed\\.$",
    ) as exc_info:
        store(client).upsert_chunk(
            vector=vector(),
            owner_subject="operator",
            source_key="doc-1",
            text="safe",
        )

    assert "synthetic backend detail" not in str(exc_info.value)
