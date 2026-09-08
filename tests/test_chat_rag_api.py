import pytest
from fastapi.testclient import TestClient

import src.api.main as api_main
from src.api.dependencies import authenticated_principal
from src.security.base import Principal

PRINCIPAL = Principal(
    subject="operator-1",
    roles=frozenset({"operator"}),
)


@pytest.fixture(autouse=True)
def preserve_dependency_overrides():
    original = dict(api_main.app.dependency_overrides)

    yield

    api_main.app.dependency_overrides.clear()
    api_main.app.dependency_overrides.update(original)


def test_chat_api_forwards_explicit_rag_true(
    monkeypatch,
):
    captured = {}

    def fake_chat(
        message,
        profile="free",
        session_id=None,
        principal=None,
        **kwargs,
    ):
        captured.update(kwargs)

        return {
            "session_id": session_id or "generated",
            "model": "model",
            "response": message,
        }

    monkeypatch.setattr(
        api_main.engine,
        "chat",
        fake_chat,
    )

    api_main.app.dependency_overrides[authenticated_principal] = lambda: PRINCIPAL

    try:
        response = TestClient(api_main.app).post(
            "/chat",
            json={
                "message": "question",
                "rag": True,
            },
        )
    finally:
        api_main.app.dependency_overrides.clear()

    assert response.status_code == 200
    assert captured == {
        "rag": True,
    }


def test_chat_api_preserves_default_non_rag_contract(
    monkeypatch,
):
    captured = {}

    def fake_chat(
        message,
        profile="free",
        session_id=None,
        principal=None,
        **kwargs,
    ):
        captured.update(kwargs)

        return {
            "session_id": session_id or "generated",
            "model": "model",
            "response": message,
        }

    monkeypatch.setattr(
        api_main.engine,
        "chat",
        fake_chat,
    )

    api_main.app.dependency_overrides[authenticated_principal] = lambda: PRINCIPAL

    try:
        response = TestClient(api_main.app).post(
            "/chat",
            json={
                "message": "question",
            },
        )
    finally:
        api_main.app.dependency_overrides.clear()

    assert response.status_code == 200
    assert captured == {}


def test_chat_api_returns_safe_rag_sources(
    monkeypatch,
):
    def fake_chat(
        message,
        profile="free",
        session_id=None,
        principal=None,
        **kwargs,
    ):
        return {
            "session_id": session_id or "generated",
            "model": "model",
            "response": "answer [Source 1]",
            "sources": [
                {
                    "label": "Source 1",
                    "source_key": "synthetic-source",
                }
            ],
        }

    monkeypatch.setattr(
        api_main.engine,
        "chat",
        fake_chat,
    )

    api_main.app.dependency_overrides[authenticated_principal] = lambda: PRINCIPAL

    response = TestClient(api_main.app).post(
        "/chat",
        json={
            "message": "question",
            "rag": True,
        },
    )

    assert response.status_code == 200
    assert response.json() == {
        "session_id": "generated",
        "model": "model",
        "response": "answer [Source 1]",
        "sources": [
            {
                "label": "Source 1",
                "source_key": "synthetic-source",
            }
        ],
    }


def test_chat_api_omits_sources_when_absent(
    monkeypatch,
):
    def fake_chat(
        message,
        profile="free",
        session_id=None,
        principal=None,
        **kwargs,
    ):
        return {
            "session_id": session_id or "generated",
            "model": "model",
            "response": "answer",
        }

    monkeypatch.setattr(
        api_main.engine,
        "chat",
        fake_chat,
    )

    api_main.app.dependency_overrides[authenticated_principal] = lambda: PRINCIPAL

    response = TestClient(api_main.app).post(
        "/chat",
        json={
            "message": "question",
        },
    )

    assert response.status_code == 200
    assert response.json() == {
        "session_id": "generated",
        "model": "model",
        "response": "answer",
    }
    assert "sources" not in response.json()
