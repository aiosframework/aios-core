import pytest
from pydantic import SecretStr

from src.core.settings import settings
from src.security.runtime import (
    _parse_roles,
    build_authenticator,
)
from src.security.static_token import (
    AuthenticationConfigurationError,
)


def test_parse_roles_normalizes_values():
    assert _parse_roles(
        " operator, approver "
    ) == frozenset(
        {
            "operator",
            "approver",
        }
    )


def test_parse_roles_allows_no_roles():
    assert _parse_roles(
        "   "
    ) == frozenset()


def test_parse_roles_rejects_empty_component():
    with pytest.raises(
        AuthenticationConfigurationError,
        match="non-empty values",
    ):
        _parse_roles(
            "operator,,approver"
        )


def test_build_authenticator_fails_closed_without_token(
    monkeypatch,
):
    monkeypatch.setattr(
        settings,
        "API_AUTH_TOKEN",
        None,
    )

    with pytest.raises(
        AuthenticationConfigurationError,
        match="not configured",
    ):
        build_authenticator()


def test_build_authenticator_uses_server_side_identity(
    monkeypatch,
):
    monkeypatch.setattr(
        settings,
        "API_AUTH_TOKEN",
        SecretStr(
            "synthetic-runtime-token"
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
        "operator,approver",
    )

    authenticator = build_authenticator()

    principal = authenticator.authenticate(
        "synthetic-runtime-token"
    )

    assert principal.subject == "operator-1"
    assert principal.roles == frozenset(
        {
            "operator",
            "approver",
        }
    )
