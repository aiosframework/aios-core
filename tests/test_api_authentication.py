from typing import Annotated

from fastapi import (
    Depends,
    FastAPI,
)
from fastapi.testclient import TestClient
from pydantic import SecretStr

from src.api.dependencies import (
    authenticated_principal,
)
from src.core.settings import settings
from src.security.base import Principal

app = FastAPI()


@app.get("/protected")
def protected(
    principal: Annotated[
        Principal,
        Depends(authenticated_principal),
    ],
):
    return {
        "subject": principal.subject,
        "roles": sorted(
            principal.roles
        ),
    }


client = TestClient(app)


def configure_authentication(
    monkeypatch,
):
    monkeypatch.setattr(
        settings,
        "API_AUTH_TOKEN",
        SecretStr(
            "synthetic-http-token"
        ),
    )
    monkeypatch.setattr(
        settings,
        "API_AUTH_SUBJECT",
        "operator-1",
    )
    monkeypatch.setattr(
        settings,
        "API_AUTH_ROLES",
        "approver,operator",
    )


def test_valid_bearer_returns_trusted_principal(
    monkeypatch,
):
    configure_authentication(
        monkeypatch
    )

    response = client.get(
        "/protected",
        headers={
            "Authorization": (
                "Bearer synthetic-http-token"
            )
        },
    )

    assert response.status_code == 200
    assert response.json() == {
        "subject": "operator-1",
        "roles": [
            "approver",
            "operator",
        ],
    }


def test_missing_bearer_fails_closed(
    monkeypatch,
):
    configure_authentication(
        monkeypatch
    )

    response = client.get(
        "/protected"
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


def test_invalid_bearer_fails_without_leaking_token(
    monkeypatch,
):
    configure_authentication(
        monkeypatch
    )

    response = client.get(
        "/protected",
        headers={
            "Authorization": (
                "Bearer wrong-token"
            )
        },
    )

    assert response.status_code == 401
    assert response.json() == {
        "detail": "Authentication failed."
    }

    assert "wrong-token" not in response.text
    assert (
        "synthetic-http-token"
        not in response.text
    )


def test_unconfigured_authentication_returns_503(
    monkeypatch,
):
    monkeypatch.setattr(
        settings,
        "API_AUTH_TOKEN",
        None,
    )

    response = client.get(
        "/protected",
        headers={
            "Authorization": (
                "Bearer any-token"
            )
        },
    )

    assert response.status_code == 503
    assert response.json() == {
        "detail": (
            "Authentication unavailable."
        )
    }

    assert "any-token" not in response.text
