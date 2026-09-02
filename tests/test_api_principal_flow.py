from fastapi.testclient import TestClient

from src.api.dependencies import authenticated_principal
from src.api.main import app
from src.core.engine import engine
from src.security.base import Principal

client = TestClient(app)


def test_authenticated_principal_reaches_engine_separately(
    monkeypatch,
):
    previous_override = (
        app.dependency_overrides.get(
            authenticated_principal
        )
    )

    trusted_principal = Principal(
        subject="trusted-operator",
        roles=frozenset(
            {
                "operator",
            }
        ),
    )

    app.dependency_overrides[
        authenticated_principal
    ] = lambda: trusted_principal

    captured = {}

    def fake_run_agent(
        agent_name,
        message,
        session_id=None,
        context=None,
        principal=None,
    ):
        captured["agent_name"] = agent_name
        captured["message"] = message
        captured["session_id"] = session_id
        captured["context"] = context
        captured["principal"] = principal

        return {
            "response": "ok",
            "metadata": {},
        }

    monkeypatch.setattr(
        engine,
        "run_agent",
        fake_run_agent,
    )

    untrusted_context = {
        "subject": "spoofed-user",
        "roles": [
            "approver",
        ],
        "approved": True,
    }

    try:
        response = client.post(
            "/agents/echo/run",
            json={
                "message": "hello",
                "context": untrusted_context,
            },
        )
    finally:
        if previous_override is None:
            app.dependency_overrides.pop(
                authenticated_principal,
                None,
            )
        else:
            app.dependency_overrides[
                authenticated_principal
            ] = previous_override

    assert response.status_code == 200

    assert (
        captured["principal"]
        is trusted_principal
    )

    assert (
        captured["principal"].subject
        == "trusted-operator"
    )

    assert (
        captured["principal"].roles
        == frozenset(
            {
                "operator",
            }
        )
    )

    assert (
        captured["context"]
        == untrusted_context
    )

    assert (
        captured["context"]["subject"]
        == "spoofed-user"
    )

    assert (
        captured["context"]["approved"]
        is True
    )
