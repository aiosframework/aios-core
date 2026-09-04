from types import SimpleNamespace

import pytest

from src.api import main as api_main
from src.core.settings import settings
from src.retrieval.base import (
    RetrievalStoreError,
    RetrievalValidationError,
    RetrievedChunk,
)
from src.retrieval.qdrant_store import (
    QdrantRetrievalStore,
)
from src.retrieval.runtime import (
    retrieval_store,
)


class FakeQdrantClient:
    def __init__(
        self,
        *,
        points=None,
        failure=None,
    ):
        self.points = [] if points is None else points
        self.failure = failure
        self.calls = []

    def query_points(
        self,
        **kwargs,
    ):
        self.calls.append(kwargs)

        if self.failure is not None:
            raise self.failure

        return SimpleNamespace(points=self.points)


def store(
    client,
):
    return QdrantRetrievalStore(
        client=client,
        collection_name="server-rag",
        max_results=8,
    )


def test_runtime_uses_server_controlled_settings():
    assert retrieval_store.collection_name == settings.RAG_COLLECTION_NAME

    assert retrieval_store.max_results == settings.RAG_MAX_RESULTS


def test_search_applies_owner_filter_and_safe_projection():
    client = FakeQdrantClient(
        points=[
            SimpleNamespace(
                payload={
                    "text": "  safe chunk  ",
                    "owner_subject": ("must-not-be-returned"),
                },
                score=0.91,
            )
        ]
    )

    result = store(client).search(
        vector=[
            0.1,
            0.2,
            0.3,
        ],
        owner_subject="  operator-a  ",
        limit=3,
    )

    assert result == [
        RetrievedChunk(
            text="safe chunk",
            score=0.91,
        )
    ]

    assert len(client.calls) == 1

    call = client.calls[0]

    assert call["collection_name"] == "server-rag"

    assert call["query"] == [
        0.1,
        0.2,
        0.3,
    ]

    assert call["limit"] == 3
    assert call["with_payload"] == ["text"]
    assert call["with_vectors"] is False

    condition = call["query_filter"].must[0]

    assert condition.key == ("owner_subject")

    assert condition.match.value == "operator-a"


@pytest.mark.parametrize(
    "owner_subject",
    (
        "",
        "   ",
    ),
)
def test_search_rejects_invalid_owner(
    owner_subject,
):
    with pytest.raises(
        RetrievalValidationError,
    ):
        store(FakeQdrantClient()).search(
            vector=[0.1],
            owner_subject=(owner_subject),
        )


@pytest.mark.parametrize(
    "limit",
    (
        0,
        9,
        True,
    ),
)
def test_search_rejects_unbounded_limit(
    limit,
):
    with pytest.raises(
        RetrievalValidationError,
    ):
        store(FakeQdrantClient()).search(
            vector=[0.1],
            owner_subject="operator",
            limit=limit,
        )


@pytest.mark.parametrize(
    "vector",
    (
        [],
        [True],
        [float("nan")],
        ["0.1"],
    ),
)
def test_search_rejects_invalid_vector(
    vector,
):
    with pytest.raises(
        RetrievalValidationError,
    ):
        store(FakeQdrantClient()).search(
            vector=vector,
            owner_subject="operator",
        )


def test_search_maps_client_failure_to_generic_error():
    client = FakeQdrantClient(failure=RuntimeError("synthetic backend detail"))

    with pytest.raises(
        RetrievalStoreError,
        match="^Vector retrieval failed\\.$",
    ) as exc_info:
        store(client).search(
            vector=[0.1],
            owner_subject="operator",
        )

    assert "synthetic backend detail" not in str(exc_info.value)


def test_search_rejects_malformed_payload():
    client = FakeQdrantClient(
        points=[
            SimpleNamespace(
                payload={"owner_subject": "operator"},
                score=0.5,
            )
        ]
    )

    with pytest.raises(
        RetrievalStoreError,
        match=("^Vector retrieval returned invalid data\\.$"),
    ):
        store(client).search(
            vector=[0.1],
            owner_subject="operator",
        )


def test_no_public_vector_retrieval_route_exists():
    paths = {
        getattr(
            route,
            "path",
            "",
        )
        for route in api_main.app.routes
    }

    assert "/retrieval" not in paths
    assert "/vectors" not in paths
    assert "/rag/search" not in paths
