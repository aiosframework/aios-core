import pytest
from fastapi.testclient import TestClient
from pydantic import SecretStr

from src.api.dependencies import authenticated_principal
from src.api.main import app
from src.core.engine import AIEngineError, AIEngineInputError, engine
from src.core.settings import settings
from src.security.base import Principal

client = TestClient(app)


def _authenticated_test_principal():
    return Principal(
        subject="test-operator"
    )


app.dependency_overrides[
    authenticated_principal
] = _authenticated_test_principal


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


def test_agents_lists_registered_agents():
    response = client.get("/agents")

    assert response.status_code == 200
    assert response.json() == {
        "agents": [
            "assistant",
            "echo",
        ]
    }


def test_run_agent(monkeypatch):
    calls = []

    def fake_run_agent(
        agent_name: str,
        message: str,
        session_id: str | None = None,
        context=None,
        principal=None,
    ):
        calls.append(
            (
                agent_name,
                message,
                session_id,
                context,
            )
        )

        return {
            "response": message,
            "metadata": {
                "agent": agent_name,
            },
        }

    monkeypatch.setattr(
        engine,
        "run_agent",
        fake_run_agent,
    )

    response = client.post(
        "/agents/echo/run",
        json={
            "message": "hello",
            "session_id": "session-123",
            "context": {
                "source": "api-test",
            },
        },
    )

    assert response.status_code == 200

    assert response.json() == {
        "response": "hello",
        "metadata": {
            "agent": "echo",
        },
    }

    assert calls == [
        (
            "echo",
            "hello",
            "session-123",
            {
                "source": "api-test",
            },
        )
    ]


def test_run_agent_maps_input_error_to_400(
    monkeypatch,
):
    def fail_run_agent(
        agent_name: str,
        message: str,
        session_id: str | None = None,
        context=None,
        principal=None,
    ):
        raise AIEngineInputError(
            f"agent not registered: {agent_name}"
        )

    monkeypatch.setattr(
        engine,
        "run_agent",
        fail_run_agent,
    )

    response = client.post(
        "/agents/missing/run",
        json={
            "message": "hello",
        },
    )

    assert response.status_code == 400
    assert response.json() == {
        "detail": "agent not registered: missing"
    }


def test_run_agent_maps_execution_error_to_502(
    monkeypatch,
):
    def fail_run_agent(
        agent_name: str,
        message: str,
        session_id: str | None = None,
        context=None,
        principal=None,
    ):
        raise AIEngineError(
            "agent execution failed"
        )

    monkeypatch.setattr(
        engine,
        "run_agent",
        fail_run_agent,
    )

    response = client.post(
        "/agents/echo/run",
        json={
            "message": "hello",
        },
    )

    assert response.status_code == 502
    assert response.json() == {
        "detail": "agent execution failed"
    }


def test_run_agent_rejects_empty_message():
    response = client.post(
        "/agents/echo/run",
        json={
            "message": "",
        },
    )

    assert response.status_code == 422


def test_tools_lists_registered_tools():
    response = client.get("/tools")

    assert response.status_code == 200
    assert response.json() == {
        "tools": [
            {
                "name": "calculator",
                "description": (
                    "Performs basic arithmetic "
                    "operations on two numbers."
                ),
            }
        ]
    }


def test_run_agent_approval_required_maps_to_409(
    monkeypatch,
):
    from src.core.engine import (
        AIEngineApprovalRequiredError,
    )

    def require_approval(
        agent_name: str,
        message: str,
        session_id: str | None = None,
        context=None,
        principal=None,
    ):
        raise AIEngineApprovalRequiredError(
            "Tool execution requires approval."
        )

    monkeypatch.setattr(
        engine,
        "run_agent",
        require_approval,
    )

    response = client.post(
        "/agents/assistant/run",
        json={
            "message": "calculate",
        },
    )

    assert response.status_code == 409
    assert response.json() == {
        "detail": (
            "Tool execution requires approval."
        )
    }

def test_run_agent_authorization_denial_maps_to_403(
    monkeypatch,
):
    from src.core.engine import (
        AIEngineAuthorizationError,
    )

    def deny_execution(
        agent_name: str,
        message: str,
        session_id: str | None = None,
        context=None,
        principal=None,
    ):
        raise AIEngineAuthorizationError(
            "Tool execution is not authorized."
        )

    monkeypatch.setattr(
        engine,
        "run_agent",
        deny_execution,
    )

    response = client.post(
        "/agents/assistant/run",
        json={
            "message": "calculate",
        },
    )

    assert response.status_code == 403
    assert response.json() == {
        "detail": (
            "Tool execution is not authorized."
        )
    }


@pytest.fixture
def production_auth_boundary(
    monkeypatch,
):
    override = app.dependency_overrides.pop(
        authenticated_principal,
        None,
    )

    monkeypatch.setattr(
        settings,
        "API_AUTH_TOKEN",
        SecretStr(
            "synthetic-route-token"
        ),
    )
    monkeypatch.setattr(
        settings,
        "API_AUTH_SUBJECT",
        "route-operator",
    )
    monkeypatch.setattr(
        settings,
        "API_AUTH_ROLES",
        "operator",
    )

    try:
        yield
    finally:
        if override is not None:
            app.dependency_overrides[
                authenticated_principal
            ] = override


def test_root_and_health_remain_public(
    production_auth_boundary,
    monkeypatch,
):
    monkeypatch.setattr(
        engine,
        "health",
        lambda: {
            "engine": "online",
            "agents": 2,
            "memory": "ready",
            "llm": "gateway_ready",
        },
    )

    root_response = client.get("/")
    health_response = client.get(
        "/health"
    )

    assert root_response.status_code == 200
    assert health_response.status_code == 200


@pytest.mark.parametrize(
    (
        "method",
        "path",
        "payload",
    ),
    [
        (
            "POST",
            "/chat",
            {
                "message": "hello",
            },
        ),
        (
            "GET",
            "/agents",
            None,
        ),
        (
            "POST",
            "/agents/echo/run",
            {
                "message": "hello",
            },
        ),
        (
            "GET",
            "/tools",
            None,
        ),
        (
            "GET",
            "/routing/profiles",
            None,
        ),
        (
            "GET",
            "/sessions/session-123/messages",
            None,
        ),
        (
            "DELETE",
            "/sessions/session-123",
            None,
        ),
    ],
)
def test_operational_routes_require_authentication(
    production_auth_boundary,
    method,
    path,
    payload,
):
    response = client.request(
        method,
        path,
        json=payload,
    )

    assert response.status_code == 401
    assert response.json() == {
        "detail": "Authentication failed."
    }
    assert (
        response.headers[
            "www-authenticate"
        ]
        == "Bearer"
    )


def test_operational_route_accepts_valid_bearer(
    production_auth_boundary,
):
    response = client.get(
        "/agents",
        headers={
            "Authorization": (
                "Bearer synthetic-route-token"
            )
        },
    )

    assert response.status_code == 200


def test_operational_route_fails_closed_when_auth_unconfigured(
    production_auth_boundary,
    monkeypatch,
):
    monkeypatch.setattr(
        settings,
        "API_AUTH_TOKEN",
        None,
    )

    response = client.get(
        "/agents",
        headers={
            "Authorization": (
                "Bearer synthetic-route-token"
            )
        },
    )

    assert response.status_code == 503
    assert response.json() == {
        "detail": (
            "Authentication unavailable."
        )
    }

    assert (
        "synthetic-route-token"
        not in response.text
    )
