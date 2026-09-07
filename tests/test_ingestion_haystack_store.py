from types import SimpleNamespace

import pytest
from haystack.document_stores.types import DuplicatePolicy

from src.ingestion.base import (
    IngestionStoreError,
    IngestionValidationError,
)
from src.ingestion.haystack_store import HaystackIngestionStore


class FakeDocumentStore:
    def __init__(
        self,
        *,
        documents=None,
        failure=None,
    ):
        self.documents = documents or []
        self.failure = failure
        self.calls = []

    def filter_documents(self, filters):
        self.calls.append(("filter_documents", filters))

        if self.failure == "filter":
            raise RuntimeError("synthetic backend detail")

        conditions = filters["conditions"]

        owner = conditions[0]["value"]
        source = conditions[1]["value"]

        return [
            document
            for document in self.documents
            if (document.meta["owner_subject"] == owner and document.meta["source_key"] == source)
        ]

    def write_documents(
        self,
        documents,
        policy,
    ):
        self.calls.append(
            (
                "write_documents",
                documents,
                policy,
            )
        )

        if self.failure == "write":
            raise RuntimeError("synthetic backend detail")

        return len(documents)

    def delete_documents(self, document_ids):
        self.calls.append(
            (
                "delete_documents",
                document_ids,
            )
        )

        if self.failure == "delete":
            raise RuntimeError("synthetic backend detail")


def adapter(document_store):
    return HaystackIngestionStore(
        document_store=document_store,
        dimensions=4,
        max_chunk_chars=100,
        max_source_key_chars=20,
    )


def fake_document(
    document_id,
    owner,
    source,
):
    return SimpleNamespace(
        id=document_id,
        meta={
            "owner_subject": owner,
            "source_key": source,
        },
    )


def test_document_ids_are_owner_and_source_bound():
    backend = FakeDocumentStore(
        documents=[
            fake_document(
                "a-1",
                "owner-a",
                "doc-1",
            ),
            fake_document(
                "a-2",
                "owner-a",
                "doc-2",
            ),
            fake_document(
                "b-1",
                "owner-b",
                "doc-1",
            ),
        ]
    )

    ids = adapter(backend).document_ids(
        owner_subject=" owner-a ",
        source_key=" doc-1 ",
    )

    assert ids == {"a-1"}

    filters = backend.calls[0][1]

    assert filters == {
        "operator": "AND",
        "conditions": [
            {
                "field": "meta.owner_subject",
                "operator": "==",
                "value": "owner-a",
            },
            {
                "field": "meta.source_key",
                "operator": "==",
                "value": "doc-1",
            },
        ],
    }


def test_write_chunk_uses_safe_metadata_and_overwrite():
    backend = FakeDocumentStore()
    store = adapter(backend)

    first = store.write_chunk(
        vector=[1.0, 0.0, 0.0, 0.0],
        owner_subject=" owner-a ",
        source_key=" doc-1 ",
        chunk_index=0,
        text=" safe chunk ",
    )

    second = store.write_chunk(
        vector=[1.0, 0.0, 0.0, 0.0],
        owner_subject="owner-a",
        source_key="doc-1",
        chunk_index=0,
        text="safe chunk",
    )

    assert first == second

    call = backend.calls[0]

    assert call[0] == "write_documents"
    assert call[2] == DuplicatePolicy.OVERWRITE

    document = call[1][0]

    assert document.id == first
    assert document.content == "safe chunk"
    assert document.meta == {
        "owner_subject": "owner-a",
        "source_key": "doc-1",
        "chunk_index": 0,
    }


def test_write_chunk_id_is_chunk_index_bound():
    backend = FakeDocumentStore()
    store = adapter(backend)

    first = store.write_chunk(
        vector=[1.0, 0.0, 0.0, 0.0],
        owner_subject="owner-a",
        source_key="doc-1",
        chunk_index=0,
        text="same chunk",
    )

    second = store.write_chunk(
        vector=[1.0, 0.0, 0.0, 0.0],
        owner_subject="owner-a",
        source_key="doc-1",
        chunk_index=1,
        text="same chunk",
    )

    assert first != second


def test_delete_ids_skips_empty_input():
    backend = FakeDocumentStore()

    adapter(backend).delete_ids([])

    assert backend.calls == []


def test_delete_ids_uses_only_supplied_ids():
    backend = FakeDocumentStore()

    adapter(backend).delete_ids(["id-1", "id-2"])

    assert backend.calls == [
        (
            "delete_documents",
            ["id-1", "id-2"],
        )
    ]


@pytest.mark.parametrize(
    ("failure", "operation", "message"),
    [
        (
            "filter",
            "inventory",
            "Ingestion document inventory failed.",
        ),
        (
            "write",
            "write",
            "Ingestion document write failed.",
        ),
        (
            "delete",
            "delete",
            "Ingestion document cleanup failed.",
        ),
    ],
)
def test_backend_failures_are_generic(
    failure,
    operation,
    message,
):
    backend = FakeDocumentStore(failure=failure)
    store = adapter(backend)

    with pytest.raises(
        IngestionStoreError,
        match="^" + message.replace(".", "\\.") + "$",
    ):
        if operation == "inventory":
            store.document_ids(
                owner_subject="owner-a",
                source_key="doc-1",
            )
        elif operation == "write":
            store.write_chunk(
                vector=[
                    1.0,
                    0.0,
                    0.0,
                    0.0,
                ],
                owner_subject="owner-a",
                source_key="doc-1",
                chunk_index=0,
                text="safe chunk",
            )
        else:
            store.delete_ids(["id-1"])


def test_invalid_chunk_index_fails_before_backend():
    backend = FakeDocumentStore()

    with pytest.raises(IngestionValidationError):
        adapter(backend).write_chunk(
            vector=[1.0, 0.0, 0.0, 0.0],
            owner_subject="owner-a",
            source_key="doc-1",
            chunk_index=-1,
            text="safe chunk",
        )

    assert backend.calls == []


@pytest.mark.parametrize(
    ("owner", "source", "text"),
    (
        ("", "doc-1", "safe"),
        ("operator", "", "safe"),
        ("operator", "x" * 21, "safe"),
        ("operator", "doc-1", ""),
        ("operator", "doc-1", "x" * 101),
    ),
)
def test_invalid_textual_inputs_fail_before_backend(
    owner,
    source,
    text,
):
    backend = FakeDocumentStore()

    with pytest.raises(IngestionValidationError):
        adapter(backend).write_chunk(
            vector=[0.1] * 4,
            owner_subject=owner,
            source_key=source,
            chunk_index=0,
            text=text,
        )

    assert backend.calls == []


@pytest.mark.parametrize(
    "bad_vector",
    (
        [],
        [0.1] * 3,
        [0.1] * 5,
        [True] * 4,
        [float("nan")] * 4,
    ),
)
def test_invalid_vectors_fail_before_backend(
    bad_vector,
):
    backend = FakeDocumentStore()

    with pytest.raises(IngestionValidationError):
        adapter(backend).write_chunk(
            vector=bad_vector,
            owner_subject="operator",
            source_key="doc-1",
            chunk_index=0,
            text="safe",
        )

    assert backend.calls == []


def test_document_id_is_owner_source_and_text_bound():
    store = adapter(FakeDocumentStore())

    base = store.write_chunk(
        vector=[0.1] * 4,
        owner_subject="owner-a",
        source_key="doc-1",
        chunk_index=0,
        text="same chunk",
    )

    different_owner = store.write_chunk(
        vector=[0.1] * 4,
        owner_subject="owner-b",
        source_key="doc-1",
        chunk_index=0,
        text="same chunk",
    )

    different_source = store.write_chunk(
        vector=[0.1] * 4,
        owner_subject="owner-a",
        source_key="doc-2",
        chunk_index=0,
        text="same chunk",
    )

    different_text = store.write_chunk(
        vector=[0.1] * 4,
        owner_subject="owner-a",
        source_key="doc-1",
        chunk_index=0,
        text="changed chunk",
    )

    assert (
        len(
            {
                base,
                different_owner,
                different_source,
                different_text,
            }
        )
        == 4
    )
