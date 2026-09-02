from src.core.settings import settings
from src.security.base import Principal
from src.security.static_token import (
    AuthenticationConfigurationError,
    StaticTokenAuthenticator,
)


def _parse_roles(
    value: str,
) -> frozenset[str]:
    normalized = value.strip()

    if not normalized:
        return frozenset()

    roles = [
        role.strip()
        for role in normalized.split(",")
    ]

    if any(
        not role
        for role in roles
    ):
        raise AuthenticationConfigurationError(
            "authentication roles must be "
            "comma-separated non-empty values."
        )

    return frozenset(roles)


def build_authenticator() -> StaticTokenAuthenticator:
    token = settings.API_AUTH_TOKEN

    if token is None:
        raise AuthenticationConfigurationError(
            "API authentication is not configured."
        )

    return StaticTokenAuthenticator(
        token=token.get_secret_value(),
        principal=Principal(
            subject=settings.API_AUTH_SUBJECT,
            roles=_parse_roles(
                settings.API_AUTH_ROLES
            ),
        ),
    )
