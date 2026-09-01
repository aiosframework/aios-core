import httpx
import pytest

from src.llm.gateway import LiteLLMGateway, LLMGatewayError


@pytest.fixture
def gateway():
    return LiteLLMGateway(
        base_url="http://litellm.test",
        api_key="test-key",
        model="aios-free",
    )


def test_gateway_ready(monkeypatch, gateway):
    monkeypatch.setattr(
        httpx,
        "get",
        lambda *args, **kwargs: httpx.Response(200),
    )

    assert gateway.is_ready() is True


def test_gateway_not_ready(monkeypatch, gateway):
    monkeypatch.setattr(
        httpx,
        "get",
        lambda *args, **kwargs: httpx.Response(503),
    )

    assert gateway.is_ready() is False


def test_chat_success(monkeypatch, gateway):
    monkeypatch.setattr(
        httpx,
        "post",
        lambda *args, **kwargs: httpx.Response(
            200,
            json={
                "choices": [
                    {
                        "message": {
                            "content": "hello from model",
                        }
                    }
                ]
            },
        ),
    )

    result = gateway.chat([{"role": "user", "content": "hello"}])

    assert result == {
        "model": "aios-free",
        "response": "hello from model",
    }


def test_chat_upstream_error(monkeypatch, gateway):
    monkeypatch.setattr(
        httpx,
        "post",
        lambda *args, **kwargs: httpx.Response(
            401,
            json={
                "error": {
                    "message": "invalid API key",
                }
            },
        ),
    )

    with pytest.raises(
        LLMGatewayError,
        match="LiteLLM returned HTTP 401",
    ):
        gateway.chat([{"role": "user", "content": "hello"}])


def test_chat_unreachable(monkeypatch, gateway):
    request = httpx.Request(
        "POST",
        "http://litellm.test/v1/chat/completions",
    )

    def fail(*args, **kwargs):
        raise httpx.ConnectError(
            "connection failed",
            request=request,
        )

    monkeypatch.setattr(httpx, "post", fail)

    with pytest.raises(
        LLMGatewayError,
        match="LiteLLM gateway is unreachable",
    ):
        gateway.chat([{"role": "user", "content": "hello"}])


def test_chat_model_override(monkeypatch, gateway):
    captured = {}

    def fake_post(*args, **kwargs):
        captured["json"] = kwargs["json"]
        return httpx.Response(
            200,
            json={
                "choices": [
                    {
                        "message": {
                            "content": "routed response",
                        }
                    }
                ]
            },
        )

    monkeypatch.setattr(httpx, "post", fake_post)

    result = gateway.chat(
        [{"role": "user", "content": "hello"}],
        model="aios-default",
    )

    assert captured["json"]["model"] == "aios-default"
    assert result["model"] == "aios-default"


def test_chat_strips_response_whitespace(monkeypatch, gateway):
    monkeypatch.setattr(
        httpx,
        "post",
        lambda *args, **kwargs: httpx.Response(
            200,
            json={
                "choices": [
                    {
                        "message": {
                            "content": "\n\n  normalized response  \n",
                        }
                    }
                ]
            },
        ),
    )

    result = gateway.chat(
        [{"role": "user", "content": "hello"}]
    )

    assert result["response"] == "normalized response"


def test_chat_disables_reasoning_output(
    monkeypatch,
    gateway,
):
    captured_payload = {}

    def fake_post(*args, **kwargs):
        captured_payload.update(kwargs["json"])

        return httpx.Response(
            200,
            json={
                "choices": [
                    {
                        "message": {
                            "content": "clean response",
                        }
                    }
                ]
            },
        )

    monkeypatch.setattr(
        httpx,
        "post",
        fake_post,
    )

    result = gateway.chat(
        [
            {
                "role": "user",
                "content": "hello",
            }
        ]
    )

    assert result["response"] == "clean response"

    assert captured_payload["reasoning"] == {
        "enabled": False,
        "exclude": True,
    }
