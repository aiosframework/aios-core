import pytest
from fastapi import HTTPException
from fastapi.testclient import TestClient

from src.api.dependencies import (
    authenticated_principal,
    require_api_capability,
)
from src.api.main import app, engine
from src.security.authorization import (
    ROLE_CAPABILITIES,
    Capability,
    principal_has_capability,
)
from src.security.base import Principal

OPERATOR = Principal(
    subject="api-operator",
    roles=frozenset({"operator"}),
)


def test_operator_has_all_api_capabilities():
    api_capabilities = {
        Capability.INVENTORY_READ,
        Capability.CHAT_EXECUTE,
        Capability.AGENT_EXECUTE,
        Capability.SESSION_READ,
        Capability.SESSION_DELETE,
    }

    for capability in api_capabilities:
        assert principal_has_capability(
            OPERATOR,
            capability,
        )


def test_capability_dependency_does_not_cross_authorize(
    monkeypatch,
):
    chat_runner = Principal(
        subject="chat-runner",
        roles=frozenset({"chat-runner"}),
    )

    monkeypatch.setitem(
        ROLE_CAPABILITIES,
        "chat-runner",
        frozenset(
            {
                Capability.CHAT_EXECUTE,
            }
        ),
    )

    chat_dependency = require_api_capability(Capability.CHAT_EXECUTE)

    agent_dependency = require_api_capability(Capability.AGENT_EXECUTE)

    assert chat_dependency(chat_runner) == chat_runner

    with pytest.raises(
        HTTPException,
    ) as exc_info:
        agent_dependency(chat_runner)

    assert exc_info.value.status_code == 403


def test_viewer_cannot_reach_execution_or_session_engine(
    monkeypatch,
):
    viewer = Principal(
        subject="api-viewer",
        roles=frozenset({"viewer"}),
    )

    def unexpected(*args, **kwargs):
        raise AssertionError("Engine boundary was reached.")

    monkeypatch.setattr(
        engine,
        "chat",
        unexpected,
    )

    monkeypatch.setattr(
        engine,
        "run_agent",
        unexpected,
    )

    monkeypatch.setattr(
        engine,
        "get_session_messages",
        unexpected,
    )

    monkeypatch.setattr(
        engine,
        "clear_session",
        unexpected,
    )

    previous = app.dependency_overrides.get(authenticated_principal)

    app.dependency_overrides[authenticated_principal] = lambda: viewer

    try:
        with TestClient(app) as client:
            responses = (
                client.post(
                    "/chat",
                    json={
                        "message": "hello",
                    },
                ),
                client.post(
                    "/agents/echo/run",
                    json={
                        "message": "hello",
                        "context": {
                            "role": "operator",
                            "roles": ["operator"],
                            "capability": ("agent.execute"),
                        },
                    },
                ),
                client.get("/sessions/session-1/messages"),
                client.delete("/sessions/session-1"),
            )
    finally:
        if previous is None:
            app.dependency_overrides.pop(
                authenticated_principal,
                None,
            )
        else:
            app.dependency_overrides[authenticated_principal] = previous

    for response in responses:
        assert response.status_code == 403
        assert response.json() == {"detail": ("Operation is not authorized.")}
