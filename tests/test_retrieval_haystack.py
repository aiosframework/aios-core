from types import SimpleNamespace

import pytest

from src.retrieval.base import (
    RetrievalStoreError,
    RetrievalValidationError,
    RetrievedChunk,
)
from src.retrieval.haystack_store import (
    HaystackRetrievalStore,
)


class FakeRetriever:
    def __init__(
        self,
        *,
        response=None,
        failure=None,
    ):
        self.response = response if response is not None else {"documents": []}
        self.failure = failure
        self.calls = []

    def run(self, **kwargs):
        self.calls.append(kwargs)

        if self.failure:
            raise RuntimeError("synthetic backend detail")

        return self.response


def make_store(
    monkeypatch,
    *,
    response=None,
    failure=None,
    max_results=8,
):
    fake = FakeRetriever(
        response=response,
        failure=failure,
    )

    def factory(**kwargs):
        fake.init_kwargs = kwargs
        return fake

    monkeypatch.setattr(
        "src.retrieval.haystack_store.QdrantEmbeddingRetriever",
        factory,
    )

    store = HaystackRetrievalStore(
        document_store=object(),
        max_results=max_results,
    )

    return store, fake


def test_owner_filter_is_server_generated(
    monkeypatch,
):
    store, fake = make_store(monkeypatch)

    store.search(
        vector=[1.0, 0.0],
        owner_subject=" owner-a ",
        limit=3,
    )

    assert fake.calls == [
        {
            "query_embedding": [1.0, 0.0],
            "filters": {
                "field": "meta.owner_subject",
                "operator": "==",
                "value": "owner-a",
            },
            "top_k": 3,
            "return_embedding": False,
        }
    ]


def test_retriever_is_configured_safely(
    monkeypatch,
):
    _, fake = make_store(
        monkeypatch,
        max_results=7,
    )

    assert fake.init_kwargs["top_k"] == 7
    assert fake.init_kwargs["return_embedding"] is False
    assert fake.init_kwargs["filter_policy"] == "replace"


def test_safe_projection_returns_only_chunk(
    monkeypatch,
):
    document = SimpleNamespace(
        content=" safe chunk ",
        score=0.75,
        meta={
            "owner_subject": "owner-a",
            "source_key": "source-a",
            "private_marker": "secret",
        },
        embedding=[1.0, 0.0],
    )

    store, _ = make_store(
        monkeypatch,
        response={"documents": [document]},
    )

    result = store.search(
        vector=[1.0, 0.0],
        owner_subject="owner-a",
        limit=1,
    )

    assert result == [
        RetrievedChunk(
            text="safe chunk",
            score=0.75,
            source_key="source-a",
        )
    ]

    assert not hasattr(
        result[0],
        "meta",
    )

    assert not hasattr(
        result[0],
        "embedding",
    )

    assert not hasattr(
        result[0],
        "owner_subject",
    )


@pytest.mark.parametrize(
    "meta",
    (
        None,
        {},
        {"owner_subject": "owner-a"},
        {
            "owner_subject": "owner-a",
            "source_key": "",
        },
        {
            "owner_subject": "owner-a",
            "source_key": 123,
        },
        {
            "owner_subject": "owner-b",
            "source_key": "source-a",
        },
    ),
)
def test_invalid_provenance_fails_closed(
    monkeypatch,
    meta,
):
    document = SimpleNamespace(
        content="safe chunk",
        score=0.75,
        meta=meta,
        embedding=[1.0, 0.0],
    )

    store, _ = make_store(
        monkeypatch,
        response={"documents": [document]},
    )

    with pytest.raises(
        RetrievalStoreError,
        match=("^Vector retrieval returned invalid data\\.$"),
    ):
        store.search(
            vector=[1.0, 0.0],
            owner_subject="owner-a",
            limit=1,
        )


@pytest.mark.parametrize(
    "vector",
    (
        [],
        "invalid",
        [True],
        [float("nan")],
        [float("inf")],
    ),
)
def test_invalid_vector_fails_before_backend(
    monkeypatch,
    vector,
):
    store, fake = make_store(monkeypatch)

    with pytest.raises(
        RetrievalValidationError,
        match="^Retrieval vector is invalid\\.$",
    ):
        store.search(
            vector=vector,
            owner_subject="owner-a",
        )

    assert fake.calls == []


@pytest.mark.parametrize(
    "owner",
    (
        "",
        "   ",
        None,
    ),
)
def test_invalid_owner_fails_before_backend(
    monkeypatch,
    owner,
):
    store, fake = make_store(monkeypatch)

    with pytest.raises(
        RetrievalValidationError,
        match="^Retrieval owner is invalid\\.$",
    ):
        store.search(
            vector=[1.0, 0.0],
            owner_subject=owner,
        )

    assert fake.calls == []


@pytest.mark.parametrize(
    "limit",
    (
        0,
        9,
        True,
    ),
)
def test_invalid_limit_fails_before_backend(
    monkeypatch,
    limit,
):
    store, fake = make_store(
        monkeypatch,
        max_results=8,
    )

    with pytest.raises(
        RetrievalValidationError,
        match="^Retrieval limit is invalid\\.$",
    ):
        store.search(
            vector=[1.0, 0.0],
            owner_subject="owner-a",
            limit=limit,
        )

    assert fake.calls == []


def test_backend_failure_is_generic(
    monkeypatch,
):
    store, _ = make_store(
        monkeypatch,
        failure=True,
    )

    with pytest.raises(
        RetrievalStoreError,
        match="^Vector retrieval failed\\.$",
    ):
        store.search(
            vector=[1.0, 0.0],
            owner_subject="owner-a",
        )


@pytest.mark.parametrize(
    "response",
    (
        None,
        {},
        {"documents": ()},
        {
            "documents": [
                SimpleNamespace(
                    content="",
                    score=0.5,
                )
            ]
        },
        {
            "documents": [
                SimpleNamespace(
                    content="safe",
                    score=float("nan"),
                )
            ]
        },
        {
            "documents": [
                SimpleNamespace(
                    content="safe",
                    score=True,
                )
            ]
        },
    ),
)
def test_invalid_backend_data_fails_closed(
    monkeypatch,
    response,
):
    actual_response = response if response is not None else "invalid"

    store, _ = make_store(
        monkeypatch,
        response=actual_response,
    )

    with pytest.raises(
        RetrievalStoreError,
        match=("^Vector retrieval returned invalid data\\.$"),
    ):
        store.search(
            vector=[1.0, 0.0],
            owner_subject="owner-a",
        )


@pytest.mark.parametrize(
    "max_results",
    (
        0,
        101,
        True,
    ),
)
def test_invalid_max_results_is_rejected(
    monkeypatch,
    max_results,
):
    monkeypatch.setattr(
        "src.retrieval.haystack_store.QdrantEmbeddingRetriever",
        lambda **kwargs: FakeRetriever(),
    )

    with pytest.raises(
        RetrievalValidationError,
        match=("^Retrieval limit configuration is invalid\\.$"),
    ):
        HaystackRetrievalStore(
            document_store=object(),
            max_results=max_results,
        )
