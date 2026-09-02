from typing import Annotated

from fastapi import (
    HTTPException,
    Security,
)
from fastapi.security import (
    HTTPAuthorizationCredentials,
    HTTPBearer,
)

from src.security.base import (
    AuthenticationError,
    Principal,
    PrincipalConfigurationError,
)
from src.security.runtime import (
    build_authenticator,
)
from src.security.static_token import (
    AuthenticationConfigurationError,
)

_bearer = HTTPBearer(
    auto_error=False
)


def authenticated_principal(
    credentials: Annotated[
        HTTPAuthorizationCredentials | None,
        Security(_bearer),
    ],
) -> Principal:
    credential = (
        None
        if credentials is None
        else credentials.credentials
    )

    try:
        authenticator = build_authenticator()
    except (
        AuthenticationConfigurationError,
        PrincipalConfigurationError,
    ) as exc:
        raise HTTPException(
            status_code=503,
            detail="Authentication unavailable.",
        ) from exc

    try:
        return authenticator.authenticate(
            credential
        )
    except AuthenticationError as exc:
        raise HTTPException(
            status_code=401,
            detail="Authentication failed.",
            headers={
                "WWW-Authenticate": "Bearer",
            },
        ) from exc
