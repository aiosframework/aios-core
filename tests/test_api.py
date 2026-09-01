from fastapi.testclient import TestClient

from src.api.main import app
from src.core.engine import AIEngineError, engine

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
    monkeypatch.setattr(
        engine,
        "chat",
        lambda message: {
            "model": "aios-free",
            "response": f"received: {message}",
        },
    )

    response = client.post(
        "/chat",
        json={"message": "hello"},
    )

    assert response.status_code == 200
    assert response.json() == {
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
    def fail_chat(_: str):
        raise AIEngineError("test upstream failure")

    monkeypatch.setattr(engine, "chat", fail_chat)

    response = client.post(
        "/chat",
        json={"message": "hello"},
    )

    assert response.status_code == 502
    assert response.json()["detail"] == "test upstream failure"
