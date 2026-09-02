import pytest

from src.security.base import (
    AuthenticationError,
    Principal,
    PrincipalConfigurationError,
)
from src.security.static_token import (
    AuthenticationConfigurationError,
    StaticTokenAuthenticator,
)


def test_principal_normalizes_trusted_identity():
    principal = Principal(
        subject=" operator-1 ",
        roles=frozenset(
            {
                " approver ",
                "operator",
            }
        ),
    )

    assert principal.subject == "operator-1"
    assert principal.roles == frozenset(
        {
            "approver",
            "operator",
        }
    )


def test_principal_rejects_empty_subject():
    with pytest.raises(
        PrincipalConfigurationError,
        match="subject must not be empty",
    ):
        Principal(
            subject="   "
        )


def test_principal_rejects_invalid_role():
    with pytest.raises(
        PrincipalConfigurationError,
        match="roles must be non-empty strings",
    ):
        Principal(
            subject="operator-1",
            roles=frozenset(
                {
                    "",
                }
            ),
        )


def test_static_token_authenticator_returns_configured_principal():
    principal = Principal(
        subject="operator-1",
        roles=frozenset(
            {
                "approver",
            }
        ),
    )
    authenticator = StaticTokenAuthenticator(
        token="synthetic-test-token",
        principal=principal,
    )

    result = authenticator.authenticate(
        "synthetic-test-token"
    )

    assert result is principal


@pytest.mark.parametrize(
    "credential",
    [
        None,
        "",
        "wrong-token",
    ],
)
def test_static_token_authenticator_fails_closed(
    credential,
):
    authenticator = StaticTokenAuthenticator(
        token="synthetic-test-token",
        principal=Principal(
            subject="operator-1"
        ),
    )

    with pytest.raises(
        AuthenticationError,
        match="Authentication failed",
    ) as exc_info:
        authenticator.authenticate(
            credential
        )

    assert "synthetic-test-token" not in str(
        exc_info.value
    )


def test_static_token_authenticator_rejects_empty_configuration():
    with pytest.raises(
        AuthenticationConfigurationError,
        match="token must not be empty",
    ):
        StaticTokenAuthenticator(
            token="",
            principal=Principal(
                subject="operator-1"
            ),
        )
