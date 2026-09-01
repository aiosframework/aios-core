from fastapi.testclient import TestClient

from src.api.main import app
from src.core.engine import AIEngineError, AIEngineInputError, engine

client = TestClient(app)


def test_root():
    response = client.get("/")

    assert response.status_code == 200
    assert response.json() == {
        "project": "AIOS",
        "version": "0.1.0",
        "status": "running",
    }


def test_health(monkeypatch):
    monkeypatch.setattr(
        engine,
        "health",
        lambda: {
            "engine": "online",
            "agents": 0,
            "memory": "ready",
            "llm": "gateway_ready",
        },
    )

    response = client.get("/health")

    assert response.status_code == 200
    assert response.json()["memory"] == "ready"
    assert response.json()["llm"] == "gateway_ready"


def test_chat(monkeypatch):
    def fake_chat(
        message: str,
        profile: str = "free",
        session_id: str | None = None,
    ):
        return {
            "session_id": session_id or "generated-session",
            "model": "aios-free",
            "response": f"received: {message}",
        }

    monkeypatch.setattr(engine, "chat", fake_chat)

    response = client.post(
        "/chat",
        json={"message": "hello"},
    )

    assert response.status_code == 200
    assert response.json() == {
        "session_id": "generated-session",
        "model": "aios-free",
        "response": "received: hello",
    }


def test_chat_rejects_empty_message():
    response = client.post(
        "/chat",
        json={"message": ""},
    )

    assert response.status_code == 422


def test_chat_maps_engine_error_to_502(monkeypatch):
    def fail_chat(
        _: str,
        profile: str = "free",
        session_id: str | None = None,
    ):
        raise AIEngineError("test upstream failure")

    monkeypatch.setattr(engine, "chat", fail_chat)

    response = client.post(
        "/chat",
        json={"message": "hello"},
    )

    assert response.status_code == 502
    assert response.json()["detail"] == "test upstream failure"


def test_chat_accepts_profile(monkeypatch):
    def fake_chat(
        message: str,
        profile: str = "free",
        session_id: str | None = None,
    ):
        return {
            "session_id": session_id or "generated-session",
            "model": f"model-for-{profile}",
            "response": message,
        }

    monkeypatch.setattr(engine, "chat", fake_chat)

    response = client.post(
        "/chat",
        json={
            "message": "hello",
            "profile": "default",
        },
    )

    assert response.status_code == 200
    assert response.json()["model"] == "model-for-default"


def test_chat_accepts_session_id(monkeypatch):
    def fake_chat(
        message: str,
        profile: str = "free",
        session_id: str | None = None,
    ):
        return {
            "session_id": session_id or "generated-session",
            "model": "aios-free",
            "response": message,
        }

    monkeypatch.setattr(engine, "chat", fake_chat)

    response = client.post(
        "/chat",
        json={
            "message": "hello",
            "session_id": "session-123",
        },
    )

    assert response.status_code == 200
    assert response.json()["session_id"] == "session-123"


def test_chat_rejects_unknown_profile(monkeypatch):
    def fail_routing(
        message: str,
        profile: str = "free",
        session_id: str | None = None,
    ):
        raise AIEngineInputError(
            f"Unknown model profile: {profile}"
        )

    monkeypatch.setattr(engine, "chat", fail_routing)

    response = client.post(
        "/chat",
        json={
            "message": "hello",
            "profile": "unknown",
        },
    )

    assert response.status_code == 400
    assert "Unknown model profile" in response.json()["detail"]


def test_routing_profiles():
    response = client.get("/routing/profiles")

    assert response.status_code == 200
    assert response.json() == {
        "profiles": {
            "free": {
                "model": "aios-free",
                "description": "Free development and smoke-test routing",
            },
            "default": {
                "model": "aios-default",
                "description": "Default general-purpose routing",
            },
        }
    }


def test_get_session_messages(monkeypatch):
    monkeypatch.setattr(
        engine,
        "get_session_messages",
        lambda session_id: [
            {
                "role": "user",
                "content": f"hello from {session_id}",
            }
        ],
    )

    response = client.get(
        "/sessions/session-123/messages"
    )

    assert response.status_code == 200
    assert response.json() == {
        "session_id": "session-123",
        "messages": [
            {
                "role": "user",
                "content": "hello from session-123",
            }
        ],
    }


def test_clear_session(monkeypatch):
    cleared = []

    def fake_clear(session_id: str):
        cleared.append(session_id)

    monkeypatch.setattr(
        engine,
        "clear_session",
        fake_clear,
    )

    response = client.delete(
        "/sessions/session-123"
    )

    assert response.status_code == 200
    assert response.json() == {
        "session_id": "session-123",
        "status": "cleared",
    }

    assert cleared == ["session-123"]


def test_memory_dependency_error_maps_to_503(monkeypatch):
    from src.core.engine import AIEngineDependencyError

    def fail_chat(
        message: str,
        profile: str = "free",
        session_id: str | None = None,
    ):
        raise AIEngineDependencyError(
            "Redis memory store is unavailable."
        )

    monkeypatch.setattr(engine, "chat", fail_chat)

    response = client.post(
        "/chat",
        json={"message": "hello"},
    )

    assert response.status_code == 503
    assert response.json() == {
        "detail": "Redis memory store is unavailable."
    }
