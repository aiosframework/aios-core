import pytest

from src.embeddings.base import (
    EmbeddingProviderError,
    EmbeddingValidationError,
)
from src.embeddings.litellm_provider import (
    LiteLLMEmbeddingProvider,
)


class FakeResponse:
    def __init__(
        self,
        *,
        status_code=200,
        payload=None,
        json_error=None,
    ):
        self.status_code = status_code
        self._payload = payload
        self._json_error = json_error

    def json(self):
        if self._json_error is not None:
            raise self._json_error

        return self._payload


def provider():
    return LiteLLMEmbeddingProvider(
        base_url="http://litellm.test",
        api_key="server-secret",
        model="aios-embedding",
        max_input_chars=20,
        dimensions=3,
        max_dimensions=8,
    )


def test_embed_uses_server_model_and_auth(
    monkeypatch,
):
    captured = {}

    def fake_post(
        url,
        *,
        headers,
        json,
        timeout,
    ):
        captured.update(
            {
                "url": url,
                "headers": headers,
                "json": json,
                "timeout": timeout,
            }
        )

        return FakeResponse(
            payload={
                "data": [
                    {
                        "embedding": [
                            0.1,
                            0.2,
                            0.3,
                        ]
                    }
                ]
            }
        )

    monkeypatch.setattr(
        "src.embeddings.litellm_provider.httpx.post",
        fake_post,
    )

    result = provider().embed(text="  hello  ")

    assert result == [
        0.1,
        0.2,
        0.3,
    ]

    assert captured["url"] == ("http://litellm.test/v1/embeddings")

    assert captured["json"] == {
        "model": "aios-embedding",
        "input": "hello",
        "dimensions": 3,
    }

    assert captured["headers"] == {"Authorization": "Bearer server-secret"}

    assert captured["timeout"] == 10


@pytest.mark.parametrize(
    "text",
    (
        "",
        "   ",
        "x" * 21,
    ),
)
def test_embed_rejects_invalid_input(
    text,
):
    with pytest.raises(EmbeddingValidationError):
        provider().embed(text=text)


@pytest.mark.parametrize(
    "embedding",
    (
        [],
        [True],
        ["0.1"],
        [float("nan")],
        [0.1, 0.2],
        [0.1] * 9,
    ),
)
def test_embed_rejects_invalid_vectors(
    monkeypatch,
    embedding,
):
    monkeypatch.setattr(
        "src.embeddings.litellm_provider.httpx.post",
        lambda *args, **kwargs: FakeResponse(payload={"data": [{"embedding": embedding}]}),
    )

    with pytest.raises(
        EmbeddingProviderError,
        match="^Embedding response is invalid\\.$",
    ):
        provider().embed(text="hello")


@pytest.mark.parametrize(
    "payload",
    (
        {},
        {"data": []},
        {"data": [{}, {}]},
        {"data": [{}]},
    ),
)
def test_embed_rejects_invalid_response_shape(
    monkeypatch,
    payload,
):
    monkeypatch.setattr(
        "src.embeddings.litellm_provider.httpx.post",
        lambda *args, **kwargs: FakeResponse(payload=payload),
    )

    with pytest.raises(
        EmbeddingProviderError,
        match="^Embedding response is invalid\\.$",
    ):
        provider().embed(text="hello")


def test_embed_maps_http_failure_to_generic_error(
    monkeypatch,
):
    import httpx

    def fail(*args, **kwargs):
        raise httpx.ConnectError("synthetic backend detail")

    monkeypatch.setattr(
        "src.embeddings.litellm_provider.httpx.post",
        fail,
    )

    with pytest.raises(
        EmbeddingProviderError,
        match="^Embedding request failed\\.$",
    ) as exc_info:
        provider().embed(text="hello")

    assert "synthetic backend detail" not in str(exc_info.value)


def test_embed_maps_non_200_to_generic_error(
    monkeypatch,
):
    monkeypatch.setattr(
        "src.embeddings.litellm_provider.httpx.post",
        lambda *args, **kwargs: FakeResponse(
            status_code=500,
            payload={"detail": "secret backend detail"},
        ),
    )

    with pytest.raises(
        EmbeddingProviderError,
        match="^Embedding request failed\\.$",
    ):
        provider().embed(text="hello")


def test_constructor_rejects_invalid_configuration():
    with pytest.raises(EmbeddingValidationError):
        LiteLLMEmbeddingProvider(
            base_url="",
            api_key="secret",
            model="aios-embedding",
            max_input_chars=20,
            dimensions=3,
            max_dimensions=8,
        )
