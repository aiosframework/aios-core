from secrets import compare_digest

from src.security.base import (
    AuthenticationError,
    Principal,
)


class AuthenticationConfigurationError(
    ValueError
):
    pass


class StaticTokenAuthenticator:
    def __init__(
        self,
        token: str,
        principal: Principal,
    ):
        if (
            not isinstance(token, str)
            or not token
        ):
            raise AuthenticationConfigurationError(
                "authentication token must "
                "not be empty."
            )

        self._token = token
        self._principal = principal

    def authenticate(
        self,
        credential: str | None,
    ) -> Principal:
        if not isinstance(
            credential,
            str,
        ):
            raise AuthenticationError(
                "Authentication failed."
            )

        valid = compare_digest(
            credential.encode("utf-8"),
            self._token.encode("utf-8"),
        )

        if not valid:
            raise AuthenticationError(
                "Authentication failed."
            )

        return self._principal
