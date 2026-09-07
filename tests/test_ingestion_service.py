import pytest

from src.embeddings.base import EmbeddingProviderError
from src.ingestion.base import IngestionStoreError
from src.ingestion.service import DocumentIngestionService
from src.ingestion.validation import deterministic_point_id


class FakeEmbeddingProvider:
    def __init__(
        self,
        events,
        *,
        fail_at=None,
    ):
        self.events = events
        self.fail_at = fail_at
        self.calls = 0

    def embed(self, *, text):
        self.calls += 1
        self.events.append(("embed", self.calls, text))

        if self.calls == self.fail_at:
            raise EmbeddingProviderError("Embedding generation failed.")

        return [float(self.calls), 0.0]


class FakeStore:
    def __init__(
        self,
        events,
        *,
        old_ids=None,
        fail_write_at=None,
        fail_delete_calls=None,
    ):
        self.events = events
        self.old_ids = set(old_ids or ())
        self.fail_write_at = fail_write_at
        self.fail_delete_calls = set(fail_delete_calls or ())
        self.write_calls = 0
        self.delete_calls = 0

    def document_ids(
        self,
        *,
        owner_subject,
        source_key,
    ):
        self.events.append(
            (
                "inventory",
                owner_subject,
                source_key,
            )
        )
        return set(self.old_ids)

    def write_chunk(
        self,
        *,
        vector,
        owner_subject,
        source_key,
        chunk_index,
        text,
    ):
        self.write_calls += 1
        self.events.append(
            (
                "write",
                self.write_calls,
                chunk_index,
                text,
            )
        )

        if self.write_calls == self.fail_write_at:
            raise IngestionStoreError("Ingestion document write failed.")

        return deterministic_point_id(
            owner_subject=owner_subject,
            source_key=source_key,
            chunk_index=chunk_index,
            text=text,
        )

    def delete_ids(self, document_ids):
        self.delete_calls += 1
        ids = tuple(document_ids)

        self.events.append(
            (
                "delete",
                self.delete_calls,
                ids,
            )
        )

        if self.delete_calls in self.fail_delete_calls:
            raise IngestionStoreError("synthetic delete failure")


def service(
    *,
    provider,
    store,
):
    return DocumentIngestionService(
        embedding_provider=provider,
        store=store,
        chunk_size=4,
        chunk_overlap=1,
        max_document_chars=100,
    )


def expected_ids():
    return (
        deterministic_point_id(
            owner_subject="owner-a",
            source_key="doc-1",
            chunk_index=0,
            text="abcd",
        ),
        deterministic_point_id(
            owner_subject="owner-a",
            source_key="doc-1",
            chunk_index=1,
            text="defg",
        ),
        deterministic_point_id(
            owner_subject="owner-a",
            source_key="doc-1",
            chunk_index=2,
            text="ghij",
        ),
    )


def test_success_embeds_before_any_write():
    events = []
    provider = FakeEmbeddingProvider(events)
    store = FakeStore(events)

    result = service(
        provider=provider,
        store=store,
    ).ingest_document(
        owner_subject="owner-a",
        source_key="doc-1",
        text="abcdefghij",
    )

    assert result == expected_ids()

    event_names = [event[0] for event in events]

    first_write = event_names.index("write")

    assert event_names[:first_write] == [
        "inventory",
        "embed",
        "embed",
        "embed",
    ]


def test_embedding_failure_causes_zero_mutation():
    events = []
    provider = FakeEmbeddingProvider(
        events,
        fail_at=2,
    )
    store = FakeStore(events)

    with pytest.raises(EmbeddingProviderError):
        service(
            provider=provider,
            store=store,
        ).ingest_document(
            owner_subject="owner-a",
            source_key="doc-1",
            text="abcdefghij",
        )

    assert not any(event[0] in {"write", "delete"} for event in events)


def test_successful_replace_deletes_only_stale_ids():
    events = []
    ids = expected_ids()

    provider = FakeEmbeddingProvider(events)
    store = FakeStore(
        events,
        old_ids={
            ids[0],
            "stale-old-1",
            "stale-old-2",
        },
    )

    result = service(
        provider=provider,
        store=store,
    ).ingest_document(
        owner_subject="owner-a",
        source_key="doc-1",
        text="abcdefghij",
    )

    assert result == ids

    delete_events = [event for event in events if event[0] == "delete"]

    assert delete_events == [
        (
            "delete",
            1,
            (
                "stale-old-1",
                "stale-old-2",
            ),
        )
    ]


def test_mid_write_failure_rolls_back_new_ids():
    events = []
    provider = FakeEmbeddingProvider(events)

    store = FakeStore(
        events,
        old_ids={"existing-old"},
        fail_write_at=2,
    )

    with pytest.raises(
        IngestionStoreError,
        match="^Ingestion document write failed\\.$",
    ):
        service(
            provider=provider,
            store=store,
        ).ingest_document(
            owner_subject="owner-a",
            source_key="doc-1",
            text="abcdefghij",
        )

    delete_events = [event for event in events if event[0] == "delete"]

    assert delete_events == [
        (
            "delete",
            1,
            (expected_ids()[0],),
        )
    ]


def test_cleanup_failure_compensates_new_ids():
    events = []
    provider = FakeEmbeddingProvider(events)

    store = FakeStore(
        events,
        old_ids={"stale-old"},
        fail_delete_calls={1},
    )

    with pytest.raises(
        IngestionStoreError,
        match=("^Ingestion document replacement failed\\.$"),
    ):
        service(
            provider=provider,
            store=store,
        ).ingest_document(
            owner_subject="owner-a",
            source_key="doc-1",
            text="abcdefghij",
        )

    delete_events = [event for event in events if event[0] == "delete"]

    assert delete_events[0] == (
        "delete",
        1,
        ("stale-old",),
    )

    assert delete_events[1] == (
        "delete",
        2,
        tuple(sorted(expected_ids())),
    )


def test_rollback_failure_is_generic():
    events = []
    provider = FakeEmbeddingProvider(events)

    store = FakeStore(
        events,
        fail_write_at=2,
        fail_delete_calls={1},
    )

    with pytest.raises(
        IngestionStoreError,
        match=("^Ingestion document rollback failed\\.$"),
    ):
        service(
            provider=provider,
            store=store,
        ).ingest_document(
            owner_subject="owner-a",
            source_key="doc-1",
            text="abcdefghij",
        )
