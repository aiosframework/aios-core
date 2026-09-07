import pytest

from src.embeddings.base import EmbeddingProviderError
from src.retrieval.base import RetrievalStoreError, RetrievedChunk
from src.retrieval.service import ChatRAGError, ChatRAGService


class FakeEmbeddingProvider:
    def __init__(self, *, fail=False):
        self.fail = fail
        self.calls = []

    def embed(self, *, text):
        self.calls.append(text)

        if self.fail:
            raise EmbeddingProviderError("sensitive embedding detail")

        return [0.1, 0.2, 0.3]


class FakeRetrievalStore:
    def __init__(self, *, chunks=(), fail=False):
        self.chunks = list(chunks)
        self.fail = fail
        self.calls = []

    def search(
        self,
        *,
        vector,
        owner_subject,
        limit=5,
    ):
        self.calls.append(
            {
                "vector": vector,
                "owner_subject": owner_subject,
                "limit": limit,
            }
        )

        if self.fail:
            raise RetrievalStoreError("sensitive retrieval detail")

        return list(self.chunks)


def service(
    *,
    embedding=None,
    store=None,
    max_results=3,
    max_query_chars=20,
    max_context_chars=100,
):
    return ChatRAGService(
        embedding_provider=(embedding or FakeEmbeddingProvider()),
        store=store or FakeRetrievalStore(),
        max_results=max_results,
        max_query_chars=max_query_chars,
        max_context_chars=max_context_chars,
    )


def test_build_context_uses_owner_scoped_retrieval():
    embedding = FakeEmbeddingProvider()
    store = FakeRetrievalStore(
        chunks=[
            RetrievedChunk(
                text="safe first chunk",
                score=0.91,
            ),
            RetrievedChunk(
                text="safe second chunk",
                score=0.82,
            ),
        ]
    )

    result = service(
        embedding=embedding,
        store=store,
    ).build_context(
        message="  synthetic question  ",
        owner_subject="owner-1",
    )

    assert embedding.calls == ["synthetic question"]
    assert store.calls == [
        {
            "vector": [0.1, 0.2, 0.3],
            "owner_subject": "owner-1",
            "limit": 3,
        }
    ]
    assert result == ("[Chunk 1]\nsafe first chunk\n\n[Chunk 2]\nsafe second chunk")


def test_context_exposes_text_only():
    result = service(
        store=FakeRetrievalStore(
            chunks=[
                RetrievedChunk(
                    text="reference text",
                    score=0.987654,
                )
            ]
        )
    ).build_context(
        message="question",
        owner_subject="owner-1",
    )

    assert "reference text" in result
    assert "0.987654" not in result
    assert "score" not in result.lower()
    assert "embedding" not in result.lower()


def test_context_is_bounded():
    result = service(
        store=FakeRetrievalStore(
            chunks=[
                RetrievedChunk(
                    text="x" * 200,
                    score=0.5,
                )
            ]
        ),
        max_context_chars=40,
    ).build_context(
        message="question",
        owner_subject="owner-1",
    )

    assert result is not None
    assert len(result) <= 40


def test_query_sent_to_embedding_is_bounded():
    embedding = FakeEmbeddingProvider()

    service(
        embedding=embedding,
        max_query_chars=5,
    ).build_context(
        message="abcdefghij",
        owner_subject="owner-1",
    )

    assert embedding.calls == ["abcde"]


def test_no_results_returns_none():
    assert (
        service().build_context(
            message="question",
            owner_subject="owner-1",
        )
        is None
    )


@pytest.mark.parametrize(
    "message",
    (
        "",
        "   ",
    ),
)
def test_invalid_query_fails_before_dependencies(
    message,
):
    embedding = FakeEmbeddingProvider()
    store = FakeRetrievalStore()

    with pytest.raises(
        ValueError,
        match="^Chat retrieval query is invalid\\.$",
    ):
        service(
            embedding=embedding,
            store=store,
        ).build_context(
            message=message,
            owner_subject="owner-1",
        )

    assert embedding.calls == []
    assert store.calls == []


def test_embedding_failure_is_generic():
    with pytest.raises(
        ChatRAGError,
        match="^Chat retrieval failed\\.$",
    ) as exc_info:
        service(embedding=FakeEmbeddingProvider(fail=True)).build_context(
            message="question",
            owner_subject="owner-1",
        )

    assert "sensitive embedding detail" not in str(exc_info.value)


def test_retrieval_failure_is_generic():
    with pytest.raises(
        ChatRAGError,
        match="^Chat retrieval failed\\.$",
    ) as exc_info:
        service(store=FakeRetrievalStore(fail=True)).build_context(
            message="question",
            owner_subject="owner-1",
        )

    assert "sensitive retrieval detail" not in str(exc_info.value)


@pytest.mark.parametrize(
    "kwargs",
    (
        {"max_results": 0},
        {"max_results": True},
        {"max_results": 101},
        {"max_query_chars": 0},
        {"max_context_chars": 0},
    ),
)
def test_invalid_configuration_is_rejected(
    kwargs,
):
    with pytest.raises(
        ValueError,
        match=("^Chat retrieval configuration is invalid\\.$"),
    ):
        service(**kwargs)
